# RAG System

Мінімальна система пошуку по технічній документації з dense, BM25 та hybrid retrieval.

## Запуск

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Додайте `.md` або `.txt` файли в `data/raw/`. Для індексації:

```powershell
python main.py ingest --chunking markdown
```

Для генерації відповідей задайте `LLM_API_KEY` у `.env`, потім запитайте:

```powershell
python main.py ask "Як налаштувати компонент?" --mode hybrid
```

Для запуску веб-API та Swagger UI:

```powershell
uvicorn main:app --reload
```

Документація API доступна за адресою `http://127.0.0.1:8000/docs`; запитання надсилаються через `POST /ask`, стан сервісу — через `GET /health`. Індекс завантажується під час запуску сервера з `data/raw/`.

Доступні режими API та CLI: `dense`, `sparse` (або `bm25`), `hybrid`. Без `LLM_API_KEY` система працює в демонстраційному режимі retrieval. Для порівняння Vector Search і Hybrid Search заповніть `data/test_queries.json` масивом об'єктів із `query` та масивом `expected_ids` (ідентифікатори чанків) або `relevant_sources` (шляхи до документів), а потім запустіть `python -m experiments.run_comparison`. Якщо `data/raw/` порожня, експеримент створить демонстраційний корпус і відповідні тестові запити. Результати Precision@k, Recall@k, MRR та середньої затримки виводяться Markdown-таблицею.

Модель embeddings за замовчуванням — `sentence-transformers/all-MiniLM-L6-v2`; вона завантажується локально під час першого запуску. ChromaDB зберігає індекс у `data/chroma_db/` (шлях можна змінити через `CHROMA_DB_PATH` у `.env`). Шляхи до корпусу та тестових запитів можна налаштувати через `RAW_DATA_DIR` і `TEST_QUERIES_PATH`.