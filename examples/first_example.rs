use embed_anything::config::TextEmbedConfig;
use embed_anything::embeddings::embed::{Embedder, EmbeddingResult};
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
use std::env;
use std::{fs, path::Path, path::PathBuf};
use tokio::io::{self, AsyncBufReadExt};
// Функция для загрузки датасета UFO-ColPali с HuggingFace Hub
use base64::Engine;
use base64::{Engine as _, engine::general_purpose};
use std::collections::HashSet;
use std::io::{Read, Write};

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

// Добавьте функцию для вычисления хеша файла по содержимому
fn compute_sha256_file(path: &str) -> Result<String, anyhow::Error> {
    let mut file = std::fs::File::open(path)?;
    let mut buffer = Vec::new();
    file.read_to_end(&mut buffer)?;

    let mut hasher = Sha256::new();
    hasher.update(&buffer);
    Ok(format!("{:x}", hasher.finalize()))
}

// Функции для работы с кэшем обработанных файлов
fn load_processed_cache() -> Result<HashSet<String>, anyhow::Error> {
    let cache_path = "ufo_dataset/processed_cache.json";
    if std::path::Path::new(cache_path).exists() {
        let content = std::fs::read_to_string(cache_path)?;
        let cache: HashSet<String> = serde_json::from_str(&content).unwrap_or_default();
        println!("Загружен кэш с {} обработанными файлами", cache.len());
        Ok(cache)
    } else {
        println!("Кэш не найден, создаем новый");
        Ok(HashSet::new())
    }
}

fn save_processed_cache(cache: &HashSet<String>) -> Result<(), anyhow::Error> {
    let cache_path = "ufo_dataset/processed_cache.json";
    let content = serde_json::to_string_pretty(cache)?;
    let mut file = std::fs::File::create(cache_path)?;
    file.write_all(content.as_bytes())?;
    println!("Сохранен кэш с {} обработанными файлами", cache.len());
    Ok(())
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
    // let image_paths = download_ufo_dataset(50).await?; // Загружаем 50 изображений
    let file_paths = vec![
        "ufo_dataset/ufo_0000.jpg".to_string(),
        "ufo_dataset/ufo_0001.jpg".to_string(),
        "ufo_dataset/ufo_0228.jpg".to_string(),
        "ufo_dataset/teleport.pdf".to_string(), // PDF файл
    ];

    // Проверяем, что файлы существуют
    for path in &file_paths {
        if !std::path::Path::new(path).exists() {
            println!("⚠️  Файл не найден: {}. Пропускаем.", path);
            continue;
        }
    }

    let mut existing_hashes: Vec<(u64, String)> = Vec::new();
    // Загружаем кэш обработанных файлов
    let mut processed_cache = load_processed_cache()?;

    // Получаем существующие хеши из Qdrant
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

    println!(
        "Найдено {} существующих записей в Qdrant",
        existing_hashes.len()
    );

    let mut new_processed_hashes = Vec::new();

    let mut points_to_upsert = Vec::new();
    let mut chunk_id = 0u64;

    // Обработка файлов (изображения + PDF)
    for file_path in file_paths.iter() {
        if !std::path::Path::new(file_path).exists() {
            continue;
        }

        if file_path.ends_with(".pdf") {
            // ОБРАБАТЫВАЕМ PDF С ПОМОЩЬЮ embed_anything
            println!("🔄 Обрабатываем PDF файл!!: {}", file_path);
            let pdf_points = process_pdf_with_embed_anything(
                &embedder,
                file_path,
                &mut processed_cache,
                &mut chunk_id,
            )
            .await?;
            points_to_upsert.extend(pdf_points);
        } else if file_path.ends_with(".jpg") || file_path.ends_with(".png") {
            // Обрабатываем изображения (существующий код)
            let image_hash = match compute_sha256_file(file_path) {
                Ok(hash) => hash,
                Err(e) => {
                    println!("Ошибка при чтении файла {}: {}", file_path, e);
                    continue;
                }
            };

            let image_name = Path::new(file_path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");

            if processed_cache.contains(&image_hash) {
                println!(
                    "⏭️  Пропускаем уже обработанный файл: {} (в локальном кэше)",
                    image_name
                );
                chunk_id += 1;
                continue;
            }

            if existing_hashes.iter().any(|(_, hash)| hash == &image_hash) {
                println!(
                    "⏭️  Пропускаем уже обработанный файл: {} (в Qdrant)",
                    image_name
                );
                processed_cache.insert(image_hash.clone());
                chunk_id += 1;
                continue;
            }

            let payload: Payload = serde_json::json!({
                "file": file_path.clone(),
                "image_name": image_name,
                "image_id": chunk_id,
                "hash": image_hash.clone(),
                "dataset": "image-colpali",
            })
            .try_into()?;

            println!("🔄 Обрабатываем изображение: {}", image_name);

            let start_time = std::time::Instant::now();
            let embeddings: Embeddings =
                embed_image_with_mean_pooling(&embedder, file_path).await?;
            let processing_time = start_time.elapsed();

            println!(
                "⏱️  Время обработки {}: {:.2?}",
                image_name, processing_time
            );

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
            new_processed_hashes.push(image_hash);
            chunk_id += 1;
        }
    }

    // Загрузка данных в Qdrant
    if !points_to_upsert.is_empty() {
        println!(
            "📤 Загружаем {} новых точек в Qdrant...",
            points_to_upsert.len()
        );
        qdrant_client
            .upsert_points(UpsertPointsBuilder::new(collection_name, points_to_upsert))
            .await?;
        println!("✅ Данные успешно загружены в Qdrant!");

        // Обновляем кэш только после успешной загрузки в Qdrant
        for hash in new_processed_hashes {
            processed_cache.insert(hash);
        }
        save_processed_cache(&processed_cache)?;
    } else {
        println!("ℹ️  Нет новых изображений для обработки - все уже в базе!");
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

        let mut sources = Vec::new();
        println!("\n🔍 Найденные релевантные изображения:");

        for (i, point) in search_result.result.iter().enumerate() {
            let image_name = point
                .payload
                .get("image_name")
                .and_then(|v| v.as_str())
                .map_or("unknown", |v| v);

            let image_path = point
                .payload
                .get("file")
                .and_then(|v| v.as_str())
                .map_or("unknown", |v| v);

            let score = point.score;
            sources.push(format!("{} (score: {:.4})", image_name, score));

            println!("{}. {} (релевантность: {:.4})", i + 1, image_name, score);
            println!("   Путь: {}", image_path);
        }

        // НОВЫЙ КОД: Используем мультимодальную модель
        // В части отображения результатов
        if let Some(top_result) = search_result.result.first() {
            let file_path = top_result
                .payload
                .get("file")
                .and_then(|v| v.as_str())
                .map_or("unknown", |v| v);

            let display_name = if let Some(page_num) = top_result.payload.get("page_number") {
                // Это PDF страница
                let page_number = page_num.as_integer().unwrap_or(0);
                format!(
                    "{} (страница {})",
                    Path::new(file_path).file_name().unwrap().to_str().unwrap(),
                    page_number
                )
            } else {
                // Это обычное изображение
                top_result
                    .payload
                    .get("image_name")
                    .and_then(|v| v.as_str())
                    .map_or("unknown", |v| v)
                    .to_string()
            };

            println!(
                "\n📖 Анализирую наиболее релевантную страницу: {}",
                display_name
            );

            // Для PDF страниц можем сохранить base64 изображение во временный файл
            let temp_image_path = if let Some(base64_img) = top_result.payload.get("base64_image") {
                if let Some(base64_str) = base64_img.as_str() {
                    let decoded = general_purpose::STANDARD.decode(base64_str)?;
                    let temp_path = format!(
                        "temp_page_{}.png",
                        top_result
                            .payload
                            .get("page_id")
                            .and_then(|v| v.as_integer())
                            .unwrap_or(0)
                    );
                    std::fs::write(&temp_path, decoded)?;
                    Some(temp_path)
                } else {
                    None
                }
            } else {
                None
            };

            let image_for_analysis = temp_image_path
                .as_ref()
                .map(|s| s.as_str())
                .unwrap_or(file_path);

            // Отправляем в мультимодальную модель
            let prompt = format!(
                "You are an assistant that analyzes documents. Look at this document page and answer the following question based on what you can see.\n\nQuestion: {}\n\nPlease provide a detailed answer based on the text, images, tables, and diagrams visible in this document page.",
                query
            );

            match get_multimodal_completion(&http_client, &prompt, image_for_analysis).await {
                Ok(response) => {
                    println!("\n🤖 Ответ Qwen 2.5 VL на основе документа:");
                    println!("{}", response);
                }
                Err(e) => {
                    println!("❌ Ошибка при обращении к Qwen 2.5 VL: {}", e);
                }
            }

            // Удаляем временный файл
            if let Some(temp_path) = temp_image_path {
                let _ = std::fs::remove_file(temp_path);
            }
        } else {
            println!(
                "❌ Не найдено релевантных документов для запроса: {}",
                query
            );
        }

        println!("\n📊 Найденные изображения: {:?}", sources);
        println!("\n💡 Проверьте открытое изображение, чтобы убедиться в правильности ответа!");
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

// Обновленная функция для работы с Qwen 2.5 VL
async fn get_multimodal_completion(
    client: &reqwest::Client,
    prompt: &str,
    image_path: &str,
) -> Result<String, anyhow::Error> {
    // Читаем изображение и кодируем в base64
    let image_bytes = fs::read(image_path)?;
    let image_base64 = general_purpose::STANDARD.encode(&image_bytes);

    println!(
        "🔍 Отправляем запрос к Qwen 2.5 VL с изображением: {}",
        image_path
    );

    let response = client
        .post("http://localhost:11434/api/generate")
        .json(&serde_json::json!({
            "model": "qwen2.5vl:7b",  // ИЗМЕНИЛИ модель на Qwen 2.5 VL
            "prompt": prompt,
            "images": [image_base64],
            "stream": false,
            "options": {
                "temperature": 0.7,
                "top_p": 0.9
            }
        }))
        .send()
        .await?
        .json::<CompletionResponse>()
        .await?;

    Ok(response.response)
}

async fn process_pdf_with_embed_anything(
    embedder: &ColPaliEmbedder,
    _pdf_path: &str, // Игнорируем переданный путь
    processed_cache: &mut HashSet<String>,
    chunk_id: &mut u64,
) -> Result<Vec<PointStruct>, anyhow::Error> {
    println!("🔄 Обрабатываем все PDF файлы в директории ufo_dataset/");

    // Ищем все PDF файлы в директории ufo_dataset
    let directory = PathBuf::from("ufo_dataset");
    let pdf_files: Vec<PathBuf> = std::fs::read_dir(&directory)?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let path = entry.path();
            if path.extension()? == "pdf" {
                Some(path)
            } else {
                None
            }
        })
        .collect();

    if pdf_files.is_empty() {
        println!("❌ Не найдено PDF файлов в директории ufo_dataset/");
        return Ok(Vec::new());
    }

    println!("📁 Найдено {} PDF файлов:", pdf_files.len());
    for pdf_file in &pdf_files {
        println!("   - {}", pdf_file.display());
    }

    let mut all_file_embed_data = Vec::new();
    let mut points = Vec::new();

    // Обрабатываем каждый PDF файл отдельно
    for pdf_file in pdf_files {
        let pdf_path_str = pdf_file.to_string_lossy();
        println!("\n🔄 Обрабатываем PDF: {}", pdf_path_str);

        // Проверяем кэш для этого файла
        let pdf_hash = compute_sha256_file(&pdf_path_str)?;
        println!("Debug: Хеш PDF файла: {}", pdf_hash);
        if processed_cache.contains(&pdf_hash) {
            println!("⏭️  Пропускаем уже обработанный PDF: {}", pdf_path_str);
            continue;
        }

        // Обрабатываем файл с batch_size=1
        let start_time = std::time::Instant::now();

        match embedder.embed_file(pdf_file.clone(), 1) {
            Ok(embedding_data) => {
                let processing_time = start_time.elapsed();
                println!(
                    "✅ Успешно обработан {}: {} страниц за {:.2?}",
                    pdf_path_str,
                    embedding_data.len(),
                    processing_time
                );

                // Обрабатываем каждую страницу PDF
                for (page_index, embed_data) in embedding_data.iter().enumerate() {
                    let empty_metadata = HashMap::new();
                    let metadata = embed_data.metadata.as_ref().unwrap_or(&empty_metadata);

                    let page_number = page_index as u32;
                    let base64_image = metadata.get("image").cloned().unwrap_or_default();

                    let payload: Payload = serde_json::json!({
                        "file": pdf_path_str,
                        "page_number": page_number,
                        "image_name": format!("{}_page_{}",
                            pdf_file.file_stem().unwrap().to_str().unwrap(),
                            page_number),
                        "page_id": *chunk_id,
                        "hash": format!("{}_{}", pdf_hash, page_number),
                        "dataset": "pdf-colpali",
                        "base64_image": base64_image,
                    })
                    .try_into()?;

                    // Обрабатываем эмбеддинги
                    let raw_embeddings = match &embed_data.embedding {
                        EmbeddingResult::MultiVector(multi_vec) => multi_vec.clone(),
                        _ => {
                            println!(
                                "⚠️  Неожиданный тип эмбеддинга для страницы {}",
                                page_number
                            );
                            continue;
                        }
                    };

                    let embeddings = apply_mean_pooling_to_vectors(&raw_embeddings)?;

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
                        vectors_options: Some(
                            qdrant_client::qdrant::vectors::VectorsOptions::Vectors(named_vectors),
                        ),
                    };

                    points.push(PointStruct::new(*chunk_id, vectors, payload));
                    *chunk_id += 1;
                }

                // Добавляем файл в кэш после успешной обработки
                processed_cache.insert(pdf_hash);
                all_file_embed_data.extend(embedding_data);
            }
            Err(e) => {
                println!("❌ Ошибка при обработке файла {}: {}", pdf_path_str, e);
                continue; // Продолжаем с следующим файлом
            }
        }
    }

    println!("\n✅ Обработка PDF завершена:");
    // println!("   Всего файлов обработано: {}", pdf_files.len());
    println!("   Всего страниц добавлено: {}", points.len());

    Ok(points)
}
// ДОБАВЛЯЕМ: Функция для применения mean pooling к векторам
fn apply_mean_pooling_to_vectors(raw_embeddings: &[Vec<f32>]) -> Result<Embeddings, anyhow::Error> {
    let x_patches = 32;
    let y_patches = 32;
    let dim = raw_embeddings.get(0).map(|v| v.len()).unwrap_or(128);

    // Если векторов меньше, чем ожидается, используем их как есть
    if raw_embeddings.len() < x_patches * y_patches {
        return Ok(Embeddings {
            original: raw_embeddings.to_vec(),
            mean_pooling_rows: raw_embeddings.to_vec(),
            mean_pooling_columns: raw_embeddings.to_vec(),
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

    // Добавляем специальные токены, если есть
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
        original: raw_embeddings.to_vec(),
        mean_pooling_rows,
        mean_pooling_columns,
    })
}
