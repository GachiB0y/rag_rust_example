use embed_anything::config::TextEmbedConfig;
use embed_anything::embeddings::embed::Embedder;
use pdfium_render::prelude::*;
use qdrant_client::qdrant::Vector;
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::{
    CreateCollectionBuilder, Distance, HnswConfigDiff, MultiVectorComparator,
    MultiVectorConfigBuilder, NamedVectors, PointStruct, PrefetchQueryBuilder, Query,
    QueryPointsBuilder, ScrollPointsBuilder, UpsertPointsBuilder, VectorParamsBuilder, Vectors,
    VectorsConfigBuilder,
};
use qdrant_client::{Payload, Qdrant};
// ...остальные импорты...
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::{fs, path::Path};
use tokio::io::{self, AsyncBufReadExt};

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

#[tokio::main]
async fn main() -> Result<(), anyhow::Error> {
    // Step 1: Инициализация клиентов
    let http_client = reqwest::Client::new();
    let qdrant_client = Qdrant::from_url("http://localhost:6334").build()?;

    // Создание embedder согласно документации
    let embedder = Embedder::from_pretrained_hf(
        "ColPali",
        "starlight-ai/colpali-v1.2-merged-onnx",
        None,
        None,
        None,
    )?;

    let collection_name = "colpali_collection";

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

        // Важно: не используйте &mut, а только сам объект!
        let vectors_config = vectors_config_builder;

        qdrant_client
            .create_collection(
                CreateCollectionBuilder::new(collection_name).vectors_config(vectors_config),
            )
            .await?;
    }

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

                // Теперь используйте vectors как аргумент:
                points_to_upsert.push(PointStruct::new(chunk_id, vectors, payload));

                // points_to_upsert.push(PointStruct::new(
                //     chunk_id,
                //     [
                //         ("original".to_string(), embeddings.original),
                //         (
                //             "mean_pooling_rows".to_string(),
                //             embeddings.mean_pooling_rows,
                //         ),
                //         (
                //             "mean_pooling_columns".to_string(),
                //             embeddings.mean_pooling_columns,
                //         ),
                //     ]
                //     .into_iter()
                //     .collect(),
                //     payload,
                // ));
            }

            chunk_id += 1;
        }
    }

    if !points_to_upsert.is_empty() {
        qdrant_client
            .upsert_points(UpsertPointsBuilder::new(collection_name, points_to_upsert))
            .await?;
    }

    // Step 4: CLI для обработки запросов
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

        // Получение эмбеддинга запроса от ColPali
        let query_embeddings = embedder.embed(&[query], Some(1), Some(false)).await?;
        let query_embedding = query_embeddings
            .get(0)
            .and_then(|e| e.to_multi_vector().ok())
            .unwrap_or_default();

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

        // Формирование контекста для Mistral
        let mut sources = Vec::new();
        let context = search_result
            .result
            .iter()
            .map(|point| {
                let file = point
                    .payload
                    .get("file")
                    .and_then(|v| v.as_str())
                    .map_or("unknown".to_string(), |v| v.to_string());
                let page_index = point
                    .payload
                    .get("page_index")
                    .and_then(|v| v.as_integer())
                    .unwrap_or(0);
                sources.push(format!("{} (page {})", file, page_index));
                format!("Page {} from {}", page_index, file)
            })
            .collect::<Vec<_>>()
            .join("\n\n");

        let prompt = format!(
            "You are an assistant that answers questions based on provided documents.\n\nDocuments:\n{}\n\nQuestion: {}",
            context, query
        );

        // Запрос к Mistral
        let response = get_completion(&http_client, &prompt).await?;
        println!("Ответ: {}", response);
        println!("Источники: {:?}", sources);
        println!("Введите следующий запрос (или 'exit' для выхода):");
    }

    Ok(())
}

// Функция для вычисления SHA-256 хеша
fn compute_sha256(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content);
    format!("{:x}", hasher.finalize())
}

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
async fn embed_image_with_mean_pooling(
    embedder: &Embedder,
    image_path: &str,
) -> Result<Embeddings, anyhow::Error> {
    // Получение мультивекторов от EmbedAnything согласно статье
    let embeddings = embedder.embed(&[image_path], None, Some(false)).await?;
    // Реализация mean pooling согласно статье ColPali
    let x_patches = 32; // ColPali: статические 32x32 патча
    let y_patches = 32;
    let dim = 128;
    // Извлекаем original мультивекторы (согласно API embed_anything)
    let original = embeddings
        .get(0)
        .map(|e| {
            e.to_multi_vector()
                .expect("Failed to convert to multi vector")
        })
        .unwrap_or_default();

    // Проверяем, что у нас достаточно векторов
    if original.len() < x_patches * y_patches {
        return Ok(Embeddings {
            original: original.clone(),
            mean_pooling_rows: original.clone(),
            mean_pooling_columns: original.clone(),
        });
    }

    let image_embeddings = &original[..x_patches * y_patches];
    let mut rows = vec![vec![0.0; dim]; x_patches];
    let mut cols = vec![vec![0.0; dim]; y_patches];

    // Mean pooling по строкам и столбцам (согласно статье)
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

    // Добавляем специальные токены (последние 6 векторов для ColPali, согласно статье)
    let special_tokens = if original.len() > x_patches * y_patches {
        &original[x_patches * y_patches..]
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
        original,
        mean_pooling_rows,
        mean_pooling_columns,
    })
}
