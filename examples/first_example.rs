use embed_anything::config::TextEmbedConfig;
use embed_anything::embeddings::embed::Embedder;
use embed_anything::embeddings::local::colpali::{ColPaliEmbed, ColPaliEmbedder};
use pdfium_render::prelude::*;
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::{
    CreateCollectionBuilder, Distance, HnswConfigDiff, MultiVectorComparator,
    MultiVectorConfigBuilder, NamedVectors, PointStruct, PrefetchQueryBuilder, Query,
    QueryPointsBuilder, ScrollPointsBuilder, UpsertPointsBuilder, VectorParamsBuilder, Vectors,
    VectorsConfigBuilder,
};
use qdrant_client::qdrant::{Vector, VectorsConfig};
use qdrant_client::{Payload, Qdrant};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::{fs, path::Path, path::PathBuf};
use tokio::io::{self, AsyncBufReadExt};
// Функция для загрузки датасета UFO-ColPali с HuggingFace Hub
use base64::Engine;

// Добавляем импорты для HuggingFace Hub
use hf_hub::api::tokio::Api;

// Структура для ответа от Mistral
#[derive(Serialize, Deserialize)]
struct CompletionResponse {
    response: String,
}

// Простая структура для мультивекторов (предполагаем, что EmbedAnything возвращает такую структуру)
#[derive(Debug)]
struct Embeddings {
    original: Vec<Vec<f32>>,
    mean_pooling_rows: Vec<Vec<f32>>,
    mean_pooling_columns: Vec<Vec<f32>>,
}

// Функция для загрузки датасета UFO-ColPali через HuggingFace Datasets API
// Обновляем основную функцию загрузки датасета для лучшего логирования
async fn download_ufo_dataset(num_samples: usize) -> Result<Vec<String>, anyhow::Error> {
    println!("Загружаем датасет UFO-ColPali через Datasets API...");

    let client = reqwest::Client::new();
    let dataset_dir = PathBuf::from("ufo_dataset");
    tokio::fs::create_dir_all(&dataset_dir).await?;

    let mut image_paths = Vec::new();
    let mut offset = 0;
    let batch_size = 50; // Загружаем по 50 записей за раз
    let mut successful_downloads = 0;
    let mut failed_downloads = 0;

    while image_paths.len() < num_samples {
        let remaining = num_samples - image_paths.len();
        let current_batch = remaining.min(batch_size);

        println!(
            "Загружаем записи с {} по {}...",
            offset,
            offset + current_batch
        );

        // Запрос к HuggingFace Datasets API
        let url = "https://datasets-server.huggingface.co/rows";
        let response = client
            .get(url)
            .query(&[
                ("dataset", "davanstrien/ufo-ColPali"),
                ("config", "default"),
                ("split", "train"),
                ("offset", &offset.to_string()),
                ("length", &current_batch.to_string()),
            ])
            .send()
            .await?;

        if !response.status().is_success() {
            return Err(anyhow::anyhow!(
                "Failed to fetch dataset: {} - {}",
                response.status(),
                response.text().await?
            ));
        }

        let json: serde_json::Value = response.json().await?;

        if let Some(rows) = json.get("rows").and_then(|r| r.as_array()) {
            println!("Получено {} записей в батче", rows.len());

            for (idx, row) in rows.iter().enumerate() {
                if image_paths.len() >= num_samples {
                    break;
                }

                let global_idx = offset + idx;

                // Извлекаем изображение из структуры данных
                match extract_image_from_row_api(row, global_idx, &dataset_dir).await {
                    Ok(Some(image_data)) => {
                        image_paths.push(image_data);
                        successful_downloads += 1;

                        if successful_downloads % 10 == 0 {
                            println!(
                                "Успешно загружено: {}, не удалось: {}",
                                successful_downloads, failed_downloads
                            );
                        }
                    }
                    Ok(None) => {
                        failed_downloads += 1;
                    }
                    Err(e) => {
                        println!("Ошибка при обработке записи {}: {}", global_idx, e);
                        failed_downloads += 1;
                    }
                }
            }

            // Если получили меньше записей, чем запрашивали - значит датасет закончился
            if rows.len() < current_batch {
                println!(
                    "Достигнут конец датасета. Всего записей: {}",
                    offset + rows.len()
                );
                break;
            }

            offset += current_batch;
        } else {
            return Err(anyhow::anyhow!("Invalid response format: no 'rows' field"));
        }

        // Добавляем небольшую паузу между батчами, чтобы не нагружать сервер
        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
    }

    println!(
        "Статистика загрузки: успешно {} из {}, не удалось: {}",
        successful_downloads,
        successful_downloads + failed_downloads,
        failed_downloads
    );

    println!(
        "Загружено {} изображений из датасета UFO-ColPali",
        image_paths.len()
    );
    Ok(image_paths)
}

// Функция для извлечения изображения из API ответа
// Исправленная функция для извлечения изображения из API ответа
async fn extract_image_from_row_api(
    row: &serde_json::Value,
    index: usize,
    dataset_dir: &Path,
) -> Result<Option<String>, anyhow::Error> {
    // Добавляем отладку первых записей
    if index < 3 {
        println!("=== DEBUG: Запись {} ===", index);
        if let Some(row_data) = row.get("row") {
            println!(
                "Поля в row: {:?}",
                row_data
                    .as_object()
                    .map(|o| o.keys().collect::<Vec<_>>())
                    .unwrap_or_default()
            );

            if let Some(image_field) = row_data.get("image") {
                println!(
                    "Содержимое поля image: {}",
                    serde_json::to_string_pretty(image_field)?
                );
            }
        }
        println!("=== Конец DEBUG ===\n");
    }

    if let Some(row_data) = row.get("row") {
        if let Some(image_field) = row_data.get("image") {
            // ИСПРАВЛЕНИЕ: Ищем URL в поле "src"
            if let Some(image_url) = image_field.get("src").and_then(|url| url.as_str()) {
                println!("Найден URL изображения {}: {}", index, image_url);
                return download_image_from_url(image_url, index, dataset_dir).await;
            }

            // Также проверяем поле "bytes" (если есть)
            if let Some(bytes_str) = image_field.get("bytes").and_then(|b| b.as_str()) {
                println!("Найдены bytes для изображения {}", index);
                return save_base64_image(bytes_str, index, dataset_dir).await;
            }
        }
    }

    println!(
        "Не удалось извлечь изображение из записи {} - не найдено поле src или bytes",
        index
    );
    Ok(None)
}

// Новая функция для загрузки изображения по URL
async fn download_image_from_url(
    image_url: &str,
    index: usize,
    dataset_dir: &Path,
) -> Result<Option<String>, anyhow::Error> {
    let client = reqwest::Client::new();

    // Определяем расширение файла из URL
    let extension = if image_url.contains(".jpg") || image_url.contains("image.jpg") {
        "jpg"
    } else if image_url.contains(".png") {
        "png"
    } else {
        "jpg" // по умолчанию
    };

    let image_path = dataset_dir.join(format!("ufo_{:04}.{}", index, extension));

    // Проверяем, не загружен ли уже файл
    if image_path.exists() {
        if let Some(path_str) = image_path.to_str() {
            return Ok(Some(path_str.to_string()));
        }
    }

    // Загружаем изображение
    match client.get(image_url).send().await {
        Ok(response) => {
            if response.status().is_success() {
                let bytes = response.bytes().await?;
                tokio::fs::write(&image_path, &bytes).await?;

                println!("Загружено изображение {}: {} байт", index, bytes.len());

                if let Some(path_str) = image_path.to_str() {
                    Ok(Some(path_str.to_string()))
                } else {
                    Ok(None)
                }
            } else {
                println!(
                    "Ошибка загрузки изображения {}: статус {}",
                    index,
                    response.status()
                );
                Ok(None)
            }
        }
        Err(e) => {
            println!("Ошибка сети при загрузке изображения {}: {}", index, e);
            Ok(None)
        }
    }
}

// Функция для сохранения base64 изображения
async fn save_base64_image(
    base64_data: &str,
    index: usize,
    dataset_dir: &Path,
) -> Result<Option<String>, anyhow::Error> {
    // Убираем префикс data:image/..;base64, если есть
    let clean_base64 = if base64_data.contains("base64,") {
        base64_data.split("base64,").nth(1).unwrap_or(base64_data)
    } else {
        base64_data
    };

    match base64::engine::general_purpose::STANDARD.decode(clean_base64) {
        Ok(image_bytes) => {
            let image_path = dataset_dir.join(format!("ufo_{:04}.png", index));
            tokio::fs::write(&image_path, &image_bytes).await?;

            if let Some(path_str) = image_path.to_str() {
                Ok(Some(path_str.to_string()))
            } else {
                Ok(None)
            }
        }
        Err(e) => {
            println!(
                "Ошибка декодирования base64 для изображения {}: {}",
                index, e
            );
            Ok(None)
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), anyhow::Error> {
    // Step 1: Инициализация клиентов
    let http_client = reqwest::Client::new();
    let qdrant_client = Qdrant::from_url("http://localhost:6334").build()?;

    // Создание embedder согласно документации
    // ИЗМЕНЯЕМ: Создание ColPali embedder локально
    println!("Загружаем модель ColPali...");
    let embedder = ColPaliEmbedder::new("vidore/colpali-v1.2-merged", None)
        .expect("Не удалось загрузить модель ColPali");
    println!("✅ Модель ColPali загружена успешно!");

    let collection_name = "colpali_ufo_collection"; // Изменили имя коллекции для UFO датасета

    // Step 2: Создание коллекции в Qdrant с поддержкой мультивекторов
    let collections = qdrant_client.list_collections().await?;
    if !collections
        .collections
        .iter()
        .any(|c| c.name == collection_name)
    {
        let mut vectors_config_builder = VectorsConfigBuilder::default();
        vectors_config_builder
            .add_named_vector_params(
                "original",
                VectorParamsBuilder::new(128, Distance::Cosine)
                    .multivector_config(MultiVectorConfigBuilder::new(
                        MultiVectorComparator::MaxSim,
                    ))
                    .hnsw_config(HnswConfigDiff {
                        m: Some(0),
                        ..Default::default()
                    })
                    .build(),
            )
            .add_named_vector_params(
                "mean_pooling_rows",
                VectorParamsBuilder::new(128, Distance::Cosine)
                    .multivector_config(MultiVectorConfigBuilder::new(
                        MultiVectorComparator::MaxSim,
                    ))
                    .build(),
            )
            .add_named_vector_params(
                "mean_pooling_columns",
                VectorParamsBuilder::new(128, Distance::Cosine)
                    .multivector_config(MultiVectorConfigBuilder::new(
                        MultiVectorComparator::MaxSim,
                    ))
                    .build(),
            );

        let vectors_config: VectorsConfig = vectors_config_builder.into();

        qdrant_client
            .create_collection(
                CreateCollectionBuilder::new(collection_name).vectors_config(vectors_config),
            )
            .await?;
    }

    // Step 3A: НОВЫЙ КОД - Загрузка и обработка UFO датасета
    let image_paths = download_ufo_dataset(50).await?; // Загружаем 50 изображений
    let mut points_to_upsert = Vec::new();
    let mut existing_hashes: Vec<(u64, String)> = Vec::new();

    let scroll_result = qdrant_client
        .scroll(
            ScrollPointsBuilder::new(collection_name)
                .limit(100)
                .with_payload(true),
        )
        .await?;
    let points = scroll_result
        .result
        .into_iter()
        .filter_map(|point| {
            let id = match point.id?.point_id_options? {
                PointIdOptions::Num(num) => num,
                _ => return None,
            };
            let hash = point.payload.get("hash")?.as_str()?.to_string();
            Some((id, hash))
        })
        .collect::<Vec<_>>();
    existing_hashes.extend(points);

    let mut chunk_id = 0u64;

    // Обработка изображений UFO датасета
    for image_path in image_paths.iter() {
        let image_hash = compute_sha256(image_path);
        let image_name = Path::new(image_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown");

        let payload: Payload = serde_json::json!({
            "file": image_path.clone(),
            "image_name": image_name,
            "image_id": chunk_id,
            "hash": image_hash.clone(),
            "dataset": "ufo-ColPali",
        })
        .try_into()?;

        if !existing_hashes.iter().any(|(_, hash)| hash == &image_hash) {
            println!("Обрабатываем изображение: {}", image_name);

            let embeddings: Embeddings =
                embed_image_with_mean_pooling(&embedder, image_path).await?;

            let mut named_vectors = NamedVectors::default();
            named_vectors = named_vectors
                .add_vector("original", Vector::new_multi(embeddings.original))
                .add_vector(
                    "mean_pooling_rows",
                    Vector::new_multi(embeddings.mean_pooling_rows),
                )
                .add_vector(
                    "mean_pooling_columns",
                    Vector::new_multi(embeddings.mean_pooling_columns),
                );

            let vectors = Vectors {
                vectors_options: Some(qdrant_client::qdrant::vectors::VectorsOptions::Vectors(
                    named_vectors,
                )),
            };

            points_to_upsert.push(PointStruct::new(chunk_id, vectors, payload));
        }

        chunk_id += 1;
    }

    // Step 3B: СТАРЫЙ КОД PDF - ЗАКОММЕНТИРОВАН
    /*
    // Step 3: Загрузка и обработка PDF-файлов
    let pdf_files = vec![
        "documents/teleport_info.pdf",
        "documents/take_short_info.pdf",
    ];
    let mut points_to_upsert = Vec::new();
    let mut existing_hashes: Vec<(u64, String)> = Vec::new();

    let scroll_result = qdrant_client
        .scroll(
            ScrollPointsBuilder::new(collection_name)
                .limit(100)
                .with_payload(true),
        )
        .await?;
    let points = scroll_result
        .result
        .into_iter()
        .filter_map(|point| {
            let id = match point.id?.point_id_options? {
                PointIdOptions::Num(num) => num,
                _ => return None,
            };
            let hash = point.payload.get("hash")?.as_str()?.to_string();
            Some((id, hash))
        })
        .collect::<Vec<_>>();
    existing_hashes.extend(points);

    // Инициализация конфигурации для эмбеддинга
    let config = TextEmbedConfig {
        chunk_size: Some(0), // Для изображений не применимо
        batch_size: Some(1),
        ..Default::default()
    };

    let mut chunk_id = 0u64;
    for pdf_path in pdf_files.iter() {
        let pages = convert_pdf_to_images(pdf_path).await?;
        let file_hash = compute_sha256(pdf_path);

        for (page_index, page_image) in pages.iter().enumerate() {
            let page_hash = compute_sha256(&format!("{}_{}", file_hash, page_index));

            let payload: Payload = serde_json::json!({
                "file": pdf_path.to_string(),
                "page_index": page_index,
                "hash": page_hash.clone(),
            })
            .try_into()?;

            if !existing_hashes.iter().any(|(_, hash)| hash == &page_hash) {
                let embeddings: Embeddings =
                    embed_image_with_mean_pooling(&embedder, &page_image).await?;

                let mut named_vectors = NamedVectors::default();
                named_vectors = named_vectors
                    .add_vector("original", Vector::new_multi(embeddings.original))
                    .add_vector(
                        "mean_pooling_rows",
                        Vector::new_multi(embeddings.mean_pooling_rows),
                    )
                    .add_vector(
                        "mean_pooling_columns",
                        Vector::new_multi(embeddings.mean_pooling_columns),
                    );

                let vectors = Vectors {
                    vectors_options: Some(qdrant_client::qdrant::vectors::VectorsOptions::Vectors(
                        named_vectors,
                    )),
                };

                points_to_upsert.push(PointStruct::new(chunk_id, vectors, payload));
            }

            chunk_id += 1;
        }
    }
    */

    // Загрузка данных в Qdrant
    if !points_to_upsert.is_empty() {
        println!("Загружаем {} точек в Qdrant...", points_to_upsert.len());
        qdrant_client
            .upsert_points(UpsertPointsBuilder::new(collection_name, points_to_upsert))
            .await?;
        println!("Данные успешно загружены в Qdrant!");
    }

    // Step 4: CLI для обработки запросов
    println!("\n=== UFO-ColPali RAG система готова! ===");
    println!("Примеры запросов: 'flying saucer', 'UFO sighting', 'alien spacecraft'");
    println!("Введите запрос (или 'exit' для выхода):");

    let mut reader = io::BufReader::new(io::stdin());
    let mut query = String::new();

    loop {
        query.clear();
        reader.read_line(&mut query).await?;
        let query = query.trim();
        if query == "exit" {
            break;
        }

        // ИСПРАВЛЯЕМ: получение эмбеддинга запроса
        println!("Создаем эмбеддинг для запроса: '{}'", query);

        let query_embed_results = embedder.embed_query(query)?;
        let query_embed_data = query_embed_results
            .get(0)
            .ok_or_else(|| anyhow::anyhow!("No query embedding returned"))?;

        let query_embedding = match &query_embed_data.embedding {
            embed_anything::embeddings::embed::EmbeddingResult::MultiVector(vectors) => {
                // Для запроса берем первый вектор или преобразуем в плоский
                if vectors.len() == 1 {
                    vectors[0].clone()
                } else {
                    // Если много векторов, можем взять первый или усреднить
                    vectors[0].clone()
                }
            }
            _ => return Err(anyhow::anyhow!("Expected MultiVector result from query")),
        };

        println!(
            "Debug: Размер эмбеддинга запроса: {}",
            query_embedding.len()
        );

        // Двухэтапный поиск согласно статье
        let search_result = qdrant_client
            .query(
                QueryPointsBuilder::new(collection_name)
                    .add_prefetch(
                        PrefetchQueryBuilder::default()
                            .query(Query::new_nearest(query_embedding.clone()))
                            .using("mean_pooling_columns")
                            .limit(100u64),
                    )
                    .add_prefetch(
                        PrefetchQueryBuilder::default()
                            .query(Query::new_nearest(query_embedding.clone()))
                            .using("mean_pooling_rows")
                            .limit(100u64),
                    )
                    .query(Query::new_nearest(query_embedding))
                    .using("original")
                    .limit(10)
                    .with_payload(true),
            )
            .await?;

        // Формирование результатов
        let mut sources = Vec::new();
        let context = search_result
            .result
            .iter()
            .map(|point| {
                let image_name = point
                    .payload
                    .get("image_name")
                    .and_then(|v| v.as_str())
                    .map_or("unknown".to_string(), |s| s.to_string());
                let score = point.score;
                sources.push(format!("{} (score: {:.4})", image_name, score));
                format!("Image: {} (relevance: {:.4})", image_name, score)
            })
            .collect::<Vec<_>>()
            .join("\n");

        let prompt = format!(
            "You are an assistant that analyzes UFO-related images and documents.\n\nRelevant images found:\n{}\n\nUser question: {}\n\nBased on the found images, provide information about UFO sightings and related phenomena.",
            context, query
        );

        // Запрос к Mistral
        let response = get_completion(&http_client, &prompt).await?;
        println!("\nОтвет: {}", response);
        println!("Найденные изображения: {:?}", sources);
        println!("\nВведите следующий запрос (или 'exit' для выхода):");
    }

    Ok(())
}

// Функция для вычисления SHA-256 хеша
fn compute_sha256(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content);
    format!("{:x}", hasher.finalize())
}

// СТАРЫЙ КОД PDF - ЗАКОММЕНТИРОВАН
/*
// Функция для конверсии PDF в изображения
async fn convert_pdf_to_images(path: &str) -> Result<Vec<String>, anyhow::Error> {
    let pdfium = Pdfium::default();
    let document = pdfium.load_pdf_from_file(path, None)?;
    let mut image_paths = Vec::new();

    let render_config = PdfRenderConfig::new()
        .set_target_width(2000)
        .set_maximum_height(2000)
        .rotate_if_landscape(PdfPageRenderRotation::Degrees90, true);

    for page_index in 0..document.pages().len() {
        let page = document.pages().get(page_index)?;
        let image = page.render_with_config(&render_config)?.as_image();
        let image_path = format!("{}_page{}.png", path, page_index);
        image.save(&image_path)?;
        image_paths.push(image_path);
    }

    Ok(image_paths)
}
*/

// Функция для получения ответа от Mistral
async fn get_completion(client: &reqwest::Client, prompt: &str) -> Result<String, anyhow::Error> {
    let response = client
        .post("http://localhost:11434/api/generate")
        .json(&serde_json::json!({
            "model": "mistral",
            "prompt": prompt,
            "stream": false
        }))
        .send()
        .await?
        .json::<CompletionResponse>()
        .await?;
    Ok(response.response)
}

// Функция для получения эмбеддингов с mean pooling
// Функция для получения эмбеддингов с mean pooling
// Функция для получения эмбеддингов с mean pooling
async fn embed_image_with_mean_pooling(
    embedder: &ColPaliEmbedder,
    image_path: &str,
) -> Result<Embeddings, anyhow::Error> {
    println!("Создаем эмбеддинги для изображения: {}", image_path);

    // ИСПРАВЛЯЕМ: используем правильный API из библиотеки
    let image_pathbuf = PathBuf::from(image_path);
    let embed_result = embedder.embed_image(image_pathbuf, None)?;

    // Извлекаем мультивектор из EmbedData
    let raw_embeddings = match &embed_result.embedding {
        embed_anything::embeddings::embed::EmbeddingResult::MultiVector(vectors) => vectors.clone(),
        _ => return Err(anyhow::anyhow!("Expected MultiVector result from ColPali")),
    };

    println!(
        "Debug: Получено {} векторов размерности {}",
        raw_embeddings.len(),
        raw_embeddings.get(0).map(|v| v.len()).unwrap_or(0)
    );

    // Реализация mean pooling согласно статье ColPali
    let x_patches = 32;
    let y_patches = 32;
    let dim = raw_embeddings.get(0).map(|v| v.len()).unwrap_or(128);

    // Проверяем, что у нас достаточно векторов
    if raw_embeddings.len() < x_patches * y_patches {
        return Ok(Embeddings {
            original: raw_embeddings.clone(),
            mean_pooling_rows: raw_embeddings.clone(),
            mean_pooling_columns: raw_embeddings.clone(),
        });
    }

    let image_embeddings = &raw_embeddings[..x_patches * y_patches];
    let mut rows = vec![vec![0.0; dim]; x_patches];
    let mut cols = vec![vec![0.0; dim]; y_patches];

    // Mean pooling по строкам и столбцам
    for i in 0..x_patches {
        for j in 0..y_patches {
            let idx = i * y_patches + j;
            if idx < image_embeddings.len() && image_embeddings[idx].len() >= dim {
                for k in 0..dim {
                    rows[i][k] += image_embeddings[idx][k] / y_patches as f32;
                    cols[j][k] += image_embeddings[idx][k] / x_patches as f32;
                }
            }
        }
    }

    // Добавляем специальные токены
    let special_tokens = if raw_embeddings.len() > x_patches * y_patches {
        &raw_embeddings[x_patches * y_patches..]
    } else {
        &[]
    };

    let mut mean_pooling_rows = rows;
    let mut mean_pooling_columns = cols;

    for token in special_tokens {
        mean_pooling_rows.push(token.clone());
        mean_pooling_columns.push(token.clone());
    }

    Ok(Embeddings {
        original: raw_embeddings,
        mean_pooling_rows,
        mean_pooling_columns,
    })
}
