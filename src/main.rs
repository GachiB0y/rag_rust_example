use anyhow::Context;
use hnsw_rs::prelude::*;
use reqwest::Client as HttpClient;
use serde::{Deserialize, Serialize};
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
    // Step 1: Создание HTTP-клиента для Ollama
    let http_client = HttpClient::new();

    // Step 2: Создание векторного хранилища HNSW
    let max_nb_connection = 15; // Количество связей в графе
    let ef_construction = 200; // Параметр для построения индекса
    let nb_elements = 10; // Максимальное количество документов
    let mut hnsw = Hnsw::<f32, DistL2>::new(
        max_nb_connection,
        nb_elements,
        16,
        ef_construction,
        DistL2 {},
    );

    // Step 3: Загрузка и обработка PDF-файлов
    let pdf_files = vec![
        "documents/teleport_info.pdf",
        "documents/take_short_info.pdf",
    ];
    let mut documents = Vec::new();

    for (i, pdf_path) in pdf_files.iter().enumerate() {
        let content = load_pdf_content(pdf_path).context(format!("Failed to load {}", pdf_path))?;
        let embedding = get_embedding(&http_client, &content).await?;
        hnsw.insert((&embedding, i)); // Сохраняем эмбеддинг в HNSW (исправлено: &[f32], usize)
        documents.push(content);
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

        // Поиск релевантных документов
        let query_embedding = get_embedding(&http_client, query).await?;
        let neighbors = hnsw.search(&query_embedding, 2, ef_construction);

        // Формирование контекста
        let context = neighbors
            .iter()
            .map(|n| documents[n.d_id as usize].as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        let prompt = format!(
            "You are an assistant that answers questions based on provided documents.\n\nDocuments:\n{}\n\nQuestion: {}",
            context, query
        );

        // Запрос к модели Mistral
        let response = get_completion(&http_client, &prompt).await?;
        println!("Ответ: {}", response);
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
