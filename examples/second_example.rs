use anyhow::Context;
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::{
    CreateCollectionBuilder, DeletePointsBuilder, Distance, GetPointsBuilder, PointStruct,
    ScrollPointsBuilder, SearchPointsBuilder, UpsertPointsBuilder, VectorParamsBuilder,
};
use qdrant_client::{Payload, Qdrant};
use reqwest::Client as HttpClient;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};
use tokio::io::{self, AsyncBufReadExt};

#[derive(Serialize, Deserialize)]
struct EmbeddingResponse {
    embedding: Vec<f32>,
}

#[derive(Serialize, Deserialize)]
struct CompletionResponse {
    response: String,
}

#[tokio::main]
async fn main() -> Result<(), anyhow::Error> {
    // Step 1: Инициализация клиентов
    let http_client = HttpClient::new();
    let qdrant_client = Qdrant::from_url("http://localhost:6334").build()?;

    let collections_name = "test_collection";

    // Step 2: Создание коллекции в Qdrant
    let collections = qdrant_client.list_collections().await?;
    if !collections
        .collections
        .iter()
        .any(|c| c.name == collections_name)
    {
        qdrant_client
            .create_collection(
                CreateCollectionBuilder::new(collections_name)
                    .vectors_config(VectorParamsBuilder::new(384, Distance::Dot)),
            )
            .await?;
    }

    // Step 3: Загрузка и обработка PDF-файлов
    let pdf_files = vec![
        "documents/teleport_info.pdf",
        "documents/take_short_info.pdf",
    ];
    let mut documents = Vec::new();
    let mut points_to_upsert = Vec::new();
    let mut existing_hashes: Vec<(u64, String)> = Vec::new();

    // Получение существующих точек из Qdrant
    let scroll_result = qdrant_client
        .scroll(
            ScrollPointsBuilder::new(collections_name)
                .limit(100)
                .with_payload(true),
        )
        .await?;
    let points = scroll_result
        .result
        .into_iter()
        .filter_map(|point| {
            let id = if let Some(PointIdOptions::Num(num)) = point.id?.point_id_options {
                Some(num)
            } else {
                None
            }?;
            let hash = point.payload.get("hash")?.as_str()?.to_string();
            Some((id, hash))
        })
        .collect::<Vec<_>>();
    existing_hashes.extend(points);

    // Проверка файлов и подготовка точек для вставки
    let mut chunk_id = 0u64;
    for pdf_path in pdf_files.iter() {
        let content = load_pdf_content(pdf_path).context(format!("Failed to load {}", pdf_path))?;
        let file_hash = compute_sha256(&content);

        // Разбиваем текст на чанки
        let chunks = split_into_chunks(&content, 200, 50); // 200 слов на чанк, перекрытие 50 слов

        for (chunk_index, chunk) in chunks.iter().enumerate() {
            let chunk_hash = compute_sha256(&format!("{}_{}", file_hash, chunk_index));

            let payload: Payload = serde_json::json!({
                "file": pdf_path.to_string(),
                "chunk_index": chunk_index,
                "hash": chunk_hash.clone(),
                "content": chunk.clone(), // Сохраняем текст чанка в payload
            })
            .try_into()?;

            // Проверяем, нужно ли обновить или добавить точку
            if !existing_hashes.iter().any(|(_, hash)| hash == &chunk_hash) {
                let embedding = get_embedding(&http_client, chunk).await?;
                points_to_upsert.push(PointStruct::new(chunk_id, embedding, payload));
            }

            documents.push(chunk.clone());
            chunk_id += 1;
        }
    }

    // Удаление точек для удалённых файлов
    let existing_files: Vec<String> = pdf_files.iter().map(|s| s.to_string()).collect();
    for (id, _) in existing_hashes {
        let point = qdrant_client
            .get_points(GetPointsBuilder::new(collections_name, vec![id.into()]).with_payload(true))
            .await?
            .result
            .into_iter()
            .next();
        if let Some(point) = point {
            if let Some(file) = point.payload.get("file").and_then(|v| v.as_str()) {
                if !existing_files.contains(&file.to_string()) {
                    qdrant_client
                        .delete_points(DeletePointsBuilder::new(collections_name).points(vec![
                            qdrant_client::qdrant::PointId {
                                point_id_options: Some(PointIdOptions::Num(id)),
                            },
                        ]))
                        .await?;
                }
            }
        }
    }

    // Вставка новых или обновлённых точек
    if !points_to_upsert.is_empty() {
        qdrant_client
            .upsert_points(UpsertPointsBuilder::new(collections_name, points_to_upsert))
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

        // Поиск релевантных документов (без фильтра)
        let query_embedding = get_embedding(&http_client, query).await?;
        let search_result = qdrant_client
            .search_points(
                SearchPointsBuilder::new(collections_name, query_embedding, 2).with_payload(true),
            )
            .await?;

        // Формирование контекста и сбор метаданных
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

                let chunk_index = point
                    .payload
                    .get("chunk_index")
                    .and_then(|v| v.as_integer())
                    .unwrap_or(0);

                sources.push(format!("{} (chunk {})", file, chunk_index));

                // Берем текст прямо из payload, а не из массива documents
                point
                    .payload
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&"No content".to_string())
                    .to_string()
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let prompt = format!(
            "You are an assistant that answers questions based on provided documents.\n\nDocuments:\n{}\n\nQuestion: {}",
            context, query
        );

        // Запрос к модели Mistral
        let response = get_completion(&http_client, &prompt).await?;
        println!("Ответ: {}", response);
        println!("Источники: {:?}", sources);
        println!("Введите следующий вопрос (или 'exit' для выхода):");
    }

    Ok(())
}

// Функция для извлечения текста из PDF
fn load_pdf_content(path: impl AsRef<Path>) -> Result<String, anyhow::Error> {
    let bytes = fs::read(path)?;
    let text = pdf_extract::extract_text_from_mem(&bytes)?;
    Ok(text)
}

// Функция для вычисления SHA-256 хеша
fn compute_sha256(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content);
    format!("{:x}", hasher.finalize())
}

// Функция для получения эмбеддингов от Ollama
async fn get_embedding(client: &HttpClient, text: &str) -> Result<Vec<f32>, anyhow::Error> {
    let response = client
        .post("http://localhost:11434/api/embeddings")
        .json(&serde_json::json!({
            "model": "all-minilm:l6-v2",
            "prompt": text
        }))
        .send()
        .await?
        .json::<EmbeddingResponse>()
        .await?;
    Ok(response.embedding)
}

// Функция для получения ответа от Mistral
async fn get_completion(client: &HttpClient, prompt: &str) -> Result<String, anyhow::Error> {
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

// Функция для разбиения текста на чанки
fn split_into_chunks(text: &str, chunk_size: usize, overlap: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut chunks = Vec::new();

    if words.is_empty() {
        return chunks;
    }

    let mut start = 0;
    while start < words.len() {
        let end = (start + chunk_size).min(words.len());
        let chunk = words[start..end].join(" ");
        chunks.push(chunk);

        if end >= words.len() {
            break;
        }

        start += chunk_size - overlap;
    }

    chunks
}
