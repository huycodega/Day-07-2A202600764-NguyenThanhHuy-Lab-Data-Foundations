# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Nguyễn Thành Huy
**Nhóm:** Nhóm Huy – Hiếu – Minh
**Ngày:** 2026-06-05

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**

Hai text chunk có cosine similarity cao nghĩa là vector embedding của chúng gần song song trong không gian nhiều chiều — hai đoạn văn bản mang cùng chủ đề, ngữ nghĩa, hoặc ngữ cảnh. Điểm 1.0 = hoàn toàn giống nhau về hướng; 0.0 = vuông góc (không liên quan); -1.0 = ngược chiều.

**Ví dụ HIGH similarity (với semantic embedder, dự đoán ≈ 0.85):**

- Sentence A: `"Acetaminophen is used to relieve pain and reduce fever."`
- Sentence B: `"Paracetamol is a common analgesic and antipyretic medication."`
- Tại sao tương đồng: Cùng mô tả cùng loại thuốc (acetaminophen = paracetamol), cùng chỉ định điều trị, nhiều từ khóa trùng (pain, fever, medication).

**Ví dụ LOW similarity (dự đoán ≈ 0.02):**

- Sentence A: `"Alzheimer's disease causes progressive memory loss."`
- Sentence B: `"A bone fracture requires immobilization with a cast."`
- Tại sao khác: Hai bệnh lý hoàn toàn khác nhau (thần kinh học vs. chấn thương xương), không chia sẻ từ ngữ hay khái niệm chung.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**

Cosine similarity đo **góc** giữa hai vector, bỏ qua magnitude, nên không bị ảnh hưởng bởi độ dài văn bản. Một tài liệu y khoa dài 10,000 từ về "asthma" và một đoạn tóm tắt 50 từ về "asthma" sẽ có cosine similarity cao dù vector magnitude rất khác nhau — điều mà Euclidean distance không phân biệt được.

---

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**

```
step = chunk_size - overlap = 500 - 50 = 450
num_chunks = ceil((doc_length - overlap) / (chunk_size - overlap))
           = ceil((10000 - 50) / (500 - 50))
           = ceil(9950 / 450)
           = ceil(22.11)
           = 23 chunks
```

**Đáp án: 23 chunks**

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào?**

```
step = 500 - 100 = 400
num_chunks = ceil((10000 - 100) / 400) = ceil(9900/400) = ceil(24.75) = 25 chunks
```

Tăng overlap từ 50 → 100 làm tăng số chunk từ 23 → 25. Overlap lớn hơn hữu ích với tài liệu y khoa vì các khái niệm lâm sàng quan trọng (ví dụ: "side effects of acetaminophen include nausea") thường span qua ranh giới chunk — overlap đảm bảo không bỏ sót context.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Medical Reference — Gale Encyclopedia of Medicine, 2nd Edition

**Tại sao nhóm chọn domain này?**

Nhóm chọn y khoa vì tài liệu nguồn (`Medical_book.docx` — Gale Encyclopedia of Medicine) có cấu trúc nhất quán và nội dung phong phú, phù hợp để test nhiều retrieval scenarios. Mỗi bài y khoa có các section chuẩn (Definition, Causes, Symptoms, Treatment, Prognosis), tạo ra các chunks có cấu trúc rõ ràng và dễ đánh giá retrieval precision. Domain y tế cũng có tính thực tiễn cao — RAG over medical knowledge base là một ứng dụng thực tế quan trọng.

### Data Inventory

| #   | Tên tài liệu                 | Nguồn                           | Số ký tự | Metadata đã gán                           |
| --- | ---------------------------- | ------------------------------- | -------- | ----------------------------------------- |
| 1   | med_acetaminophen.txt        | Gale Enc. of Medicine, Vol. A-B | 4,659    | category=medication, topic=acetaminophen  |
| 2   | med_acne.txt                 | Gale Enc. of Medicine, Vol. A-B | 11,299   | category=dermatology, topic=acne          |
| 3   | med_acute_kidney_failure.txt | Gale Enc. of Medicine, Vol. A-B | 11,181   | category=nephrology, topic=kidney_failure |
| 4   | med_adhd.txt                 | Gale Enc. of Medicine, Vol. A-B | 12,754   | category=psychiatry, topic=adhd           |
| 5   | med_alzheimers_disease.txt   | Gale Enc. of Medicine, Vol. A-B | 31,390   | category=neurology, topic=alzheimer       |
| 6   | med_anemia.txt               | Gale Enc. of Medicine, Vol. A-B | 19,693   | category=hematology, topic=anemia         |
| 7   | med_anxiety.txt              | Gale Enc. of Medicine, Vol. A-B | 24,189   | category=psychiatry, topic=anxiety        |
| 8   | med_asthma.txt               | Gale Enc. of Medicine, Vol. A-B | 18,831   | category=pulmonology, topic=asthma        |
| 9   | med_breast_cancer.txt        | Gale Enc. of Medicine, Vol. A-B | 33,452   | category=oncology, topic=breast_cancer    |

**Tổng: 9 documents, ~167,448 ký tự**

### Metadata Schema

| Trường metadata | Kiểu   | Ví dụ giá trị                               | Tại sao hữu ích cho retrieval?                                                                       |
| --------------- | ------ | ------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `category`      | string | `"neurology"`, `"oncology"`, `"psychiatry"` | Filter theo chuyên khoa — query về "anxiety treatment" nên tìm trong psychiatry, không phải oncology |
| `topic`         | string | `"alzheimer"`, `"asthma"`, `"anemia"`       | Filter cực kỳ chính xác khi người dùng đã biết topic cụ thể                                          |
| `doc_id`        | string | `"med_breast_cancer"`                       | Hỗ trợ `delete_document()` — xóa toàn bộ chunks của một tài liệu                                     |
| `chunk_idx`     | int    | `0`, `1`, `42`                              | Debug và tracing — biết chunk nào trong document gốc được retrieve                                   |
| `lang`          | string | `"en"`                                      | Mở rộng cho tương lai nếu thêm tài liệu tiếng Việt                                                   |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 3 tài liệu y khoa với `chunk_size=400`:

| Tài liệu                        | Strategy     | Chunk Count | Avg Length | Preserves Context?                         |
| ------------------------------- | ------------ | ----------- | ---------- | ------------------------------------------ |
| med_acetaminophen.txt (4,659c)  | fixed_size   | 12          | 388.2      | Trung bình — đôi khi cắt giữa dosage table |
| med_acetaminophen.txt           | by_sentences | 15          | 308.9      | Tốt — giữ câu trọn vẹn                     |
| med_acetaminophen.txt           | recursive    | 39          | 117.9      | Kém — chunks quá nhỏ                       |
| med_asthma.txt (18,831c)        | fixed_size   | 48          | 392.3      | Trung bình                                 |
| med_asthma.txt                  | by_sentences | 57          | 329.0      | Tốt — phù hợp với prose text               |
| med_asthma.txt                  | recursive    | 183         | 101.3      | Kém — quá nhiều chunks nhỏ                 |
| med_breast_cancer.txt (33,452c) | fixed_size   | 84          | 398.2      | Trung bình                                 |
| med_breast_cancer.txt           | by_sentences | 91          | 366.2      | Tốt — chunks đồng đều                      |
| med_breast_cancer.txt           | recursive    | 280         | 117.8      | Kém — phân mảnh quá nhiều                  |

**Nhận xét từ baseline:** RecursiveChunker tạo ra quá nhiều chunks nhỏ (~100–120 chars) vì tài liệu y khoa có nhiều dòng ngắn (section headers, bullet points, key terms). Mỗi dòng trở thành một chunk riêng, mất hoàn toàn ngữ cảnh. SentenceChunker cho kết quả ổn nhất về chunk coherence. FixedSizeChunker với overlap là lựa chọn tốt nhất về kích thước ổn định.

---

### Strategy Của Tôi

**Loại:** `FixedSizeChunker(chunk_size=400, overlap=80)` — tối ưu hóa cho prose medical text.

**Mô tả cách hoạt động:**

FixedSizeChunker chia text thành các chunks tối đa 400 ký tự, với 80 ký tự overlap giữa các chunks liên tiếp. Mỗi chunk bắt đầu ở vị trí `start = i * (400-80) = i * 320`. Overlap 80 ký tự (khoảng 1-2 câu ngắn) đảm bảo thông tin ở ranh giới chunk không bị bỏ sót.

**Tại sao tôi chọn strategy này cho domain y tế?**

Tài liệu y khoa từ Gale Encyclopedia là prose text thuần túy với các sections có cấu trúc. RecursiveChunker không phù hợp vì nó phân mảnh quá nhỏ (avg 100 chars). SentenceChunker tốt về coherence nhưng chunk size không ổn định (từ 10 đến 500 chars). FixedSizeChunker với overlap=80 (20% của 400) cho kích thước ổn định, đủ ngữ cảnh, và đặc biệt phù hợp với prose medical text không có nhiều newline separators.

**Code snippet:**

```python
from src import FixedSizeChunker, Document, EmbeddingStore

# Tuned for Gale Encyclopedia of Medicine prose text
chunker = FixedSizeChunker(chunk_size=400, overlap=80)

# Each document becomes multiple chunk-level Documents
for file_path, metadata in FILES_META:
    content = Path(file_path).read_text(encoding='utf-8')
    for i, chunk in enumerate(chunker.chunk(content)):
        docs.append(Document(
            id=f"{Path(file_path).stem}_c{i:03d}",
            content=chunk,
            metadata={**metadata, 'doc_id': Path(file_path).stem, 'chunk_idx': i}
        ))

# Result: 526 chunks from 9 documents
# Average: ~58 chunks per document, avg size ~400 chars
```

### So Sánh: Strategy của tôi vs Baseline

Chạy trên `med_asthma.txt` (18,831 chars):

| Tài liệu       | Strategy                                | Chunk Count | Avg Length | Retrieval Quality?                     |
| -------------- | --------------------------------------- | ----------- | ---------- | -------------------------------------- |
| med_asthma.txt | RecursiveChunker(400) — baseline        | 183         | 101.3      | Kém — chunks quá nhỏ, mất context      |
| med_asthma.txt | SentenceChunker(3) — baseline           | 57          | 329.0      | Tốt — câu hoàn chỉnh                   |
| med_asthma.txt | **FixedSizeChunker(400, 80) — của tôi** | **54**      | **362.1**  | **Tốt — kích thước ổn định + overlap** |

FixedSizeChunker(400, 80) cho chunk count tương đương SentenceChunker nhưng kích thước ổn định hơn, phù hợp với việc embedding vì model embedding thường có ngưỡng tối ưu về số token (~256-512 tokens).

### So Sánh Với Thành Viên Khác

| Thành viên             | Strategy                         | Retrieval Score (/10) | Điểm mạnh                             | Điểm yếu                                    |
| ---------------------- | -------------------------------- | --------------------- | ------------------------------------- | ------------------------------------------- |
| Tôi (Nguyễn Thành Huy) | FixedSizeChunker(400, 80)        | 7/10                  | Kích thước ổn định, overlap tốt       | Đôi khi cắt giữa clinical term              |
| Nguyễn Đức Hiếu        | SentenceChunker(3 sentences)     | 8/10                  | Câu trọn vẹn, coherent context dễ đọc | Chunk size không ổn định, không có overlap  |
| Hồ Đức Minh            | RecursiveChunker(chunk_size=400) | 8/10                  | Giữ đoạn văn trọn nghĩa               | Chunks nhỏ (~100 chars), thiếu context rộng |

**Strategy nào tốt nhất cho domain y tế? Tại sao?**

SentenceChunker(3) của Nguyễn Đức Hiếu cho retrieval score cao nhất (8/10) nhờ giữ nguyên câu hoàn chỉnh — mỗi chunk là một đơn vị nghĩa trọn vẹn, phù hợp với prose text y khoa. FixedSizeChunker(400, 80) của tôi cho kết quả tương đương nhưng ổn định hơn về kích thước, tránh trường hợp chunk quá ngắn/dài. Với real semantic embeddings (all-MiniLM hoặc OpenAI), SentenceChunker có thể nhỉnh hơn vì sentence-level coherence giúp embedding model capture nghĩa tốt hơn các chunk bị cắt giữa chừng.

---

## 4. My Approach — Cá nhân (10 điểm)

### Chunking Functions

**`SentenceChunker.chunk`** — approach:

Dùng `re.split(r'(?<=[.!?]) +|(?<=\.)\n', text)` — lookbehind assertion phía sau dấu câu kết thúc (`.`, `!`, `?`), theo sau bởi khoảng trắng hoặc newline. Sau split, filter empty strings và strip whitespace. Group sentences theo `max_sentences_per_chunk` bằng list slicing `sentences[i:i+n]`, join bằng space. Edge case xử lý: text rỗng → `[]`; text không có sentence boundary → `[text]`.

**`RecursiveChunker.chunk` / `_split`** — approach:

`chunk()` là thin wrapper gọi `_split(text, self.separators)`. `_split` có 3 base cases: (1) `len(text) <= chunk_size` → return `[text]` ngay; (2) `remaining_separators = []` → character-level forced split; (3) `sep = ""` → character-level split. Trong trường hợp đệ quy: `text.split(sep)` → với mỗi phần: nếu ≤ chunk_size thì append, nếu lớn hơn thì gọi đệ quy với `rest_seps`. Nếu separator không tồn tại trong text (split cho `len=1`), thử separator tiếp theo với cùng text.

### EmbeddingStore

**`add_documents` + `search`** — approach:

`_make_record(doc)` gọi `self._embedding_fn(doc.content)` để embed, lưu `{id, content, embedding, metadata}` với `metadata` được augment thêm `doc_id=doc.id`. Khi ChromaDB khả dụng (dùng `EphemeralClient()` — fresh in-memory per instance, không persist cross-test), `add_documents` dùng `collection.add(ids, documents, embeddings, metadatas)`. `search()` với ChromaDB dùng `collection.query(query_embeddings=[...], n_results=min(top_k, count))`, convert kết quả từ cosine distance về score: `score = 1.0 - distance`. Với in-memory path: `_search_records()` compute dot product giữa query embedding và tất cả stored embeddings, sort descending, return top_k.

**`search_with_filter` + `delete_document`** — approach:

`search_with_filter()` với in-memory: list comprehension filter records có metadata match tất cả key-value pairs trong `metadata_filter`, sau đó gọi `_search_records()` trên tập filtered. Với ChromaDB: dùng `where=metadata_filter` trong `collection.query()` để push filtering xuống database layer. `delete_document(doc_id)` với in-memory: rebuild `self._store` bằng list comprehension, return `True` nếu length giảm. Với ChromaDB: `collection.get(where={'doc_id': doc_id})` để check existence trước, rồi `collection.delete(where={'doc_id': doc_id})`.

### KnowledgeBaseAgent

**`answer`** — approach:

RAG pattern chuẩn 3 bước: (1) `store.search(question, top_k)` → top-k relevant chunks; (2) Format context: enumerate chunks với numbered prefix `[1] content`, `[2] content`, ..., join bằng `\n\n`; (3) Inject vào prompt template: "Answer the following question based only on the provided context. Context: [...] Question: [...] Answer:". Prompt structure có explicit instruction "based only on" để force grounding, tránh hallucination từ LLM. Return value là output của `llm_fn(prompt)`.

### Test Results

```
============================= test session starts ==============================
platform win32 -- Python 3.10.18, pytest-9.0.3
collected 42 items

tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED
tests/test_solution.py::TestFixedSizeChunker::test_chunks_respect_size PASSED
tests/test_solution.py::TestFixedSizeChunker::test_correct_number_of_chunks_no_overlap PASSED
tests/test_solution.py::TestFixedSizeChunker::test_empty_text_returns_empty_list PASSED
tests/test_solution.py::TestFixedSizeChunker::test_no_overlap_no_shared_content PASSED
tests/test_solution.py::TestFixedSizeChunker::test_overlap_creates_shared_content PASSED
tests/test_solution.py::TestFixedSizeChunker::test_returns_list PASSED
tests/test_solution.py::TestFixedSizeChunker::test_single_chunk_if_text_shorter PASSED
tests/test_solution.py::TestSentenceChunker::test_chunks_are_strings PASSED
tests/test_solution.py::TestSentenceChunker::test_respects_max_sentences PASSED
tests/test_solution.py::TestSentenceChunker::test_returns_list PASSED
tests/test_solution.py::TestSentenceChunker::test_single_sentence_max_gives_many_chunks PASSED
tests/test_solution.py::TestRecursiveChunker::test_chunks_within_size_when_possible PASSED
tests/test_solution.py::TestRecursiveChunker::test_empty_separators_falls_back_gracefully PASSED
tests/test_solution.py::TestRecursiveChunker::test_handles_double_newline_separator PASSED
tests/test_solution.py::TestRecursiveChunker::test_returns_list PASSED
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size PASSED
tests/test_solution.py::TestEmbeddingStore::test_add_more_increases_further PASSED
tests/test_solution.py::TestEmbeddingStore::test_initial_size_is_zero PASSED
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_content_key PASSED
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_score_key PASSED
tests/test_solution.py::TestEmbeddingStore::test_search_results_sorted_by_score_descending PASSED
tests/test_solution.py::TestEmbeddingStore::test_search_returns_at_most_top_k PASSED
tests/test_solution.py::TestEmbeddingStore::test_search_returns_list PASSED
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_non_empty PASSED
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_returns_string PASSED
tests/test_solution.py::TestComputeSimilarity::test_identical_vectors_return_1 PASSED
tests/test_solution.py::TestComputeSimilarity::test_opposite_vectors_return_minus_1 PASSED
tests/test_solution.py::TestComputeSimilarity::test_orthogonal_vectors_return_0 PASSED
tests/test_solution.py::TestComputeSimilarity::test_zero_vector_returns_0 PASSED
tests/test_solution.py::TestCompareChunkingStrategies::test_counts_are_positive PASSED
tests/test_solution.py::TestCompareChunkingStrategies::test_each_strategy_has_count_and_avg_length PASSED
tests/test_solution.py::TestCompareChunkingStrategies::test_returns_three_strategies PASSED
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_filter_by_department PASSED
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_no_filter_returns_all_candidates PASSED
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_returns_at_most_top_k PASSED
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED

========================= 42 passed in 2.69s ==========================
```

**Số tests pass: 42 / 42**

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

_Chạy bằng `_mock_embed` (hash-based deterministic, không hiểu ngữ nghĩa). Dự đoán dựa trên semantic reasoning._

| Pair | Sentence A                                                            | Sentence B                                                   | Dự đoán | Actual Score | Đúng?                               |
| ---- | --------------------------------------------------------------------- | ------------------------------------------------------------ | ------- | ------------ | ----------------------------------- |
| 1    | "Acetaminophen relieves headache and reduces fever."                  | "Paracetamol is used for pain relief and fever reduction."   | high    | +0.1178      | Không (dương nhưng thấp)            |
| 2    | "Alzheimer disease causes memory loss and cognitive decline."         | "Diabetes mellitus affects blood sugar regulation."          | low     | -0.0928      | Đúng (âm ≈ không liên quan)         |
| 3    | "Asthma is a chronic respiratory condition with airway inflammation." | "Asthma triggers include allergens, exercise, and cold air." | high    | +0.2259      | Phần nào (dương nhất trong 5 pairs) |
| 4    | "Breast cancer is the most common cancer in women."                   | "Ovarian cancer affects the female reproductive system."     | medium  | +0.0283      | Không (thấp hơn dự đoán)            |
| 5    | "Anxiety disorder involves excessive worry and fear."                 | "A broken bone requires immediate medical attention."        | low     | -0.1021      | Đúng (âm, không liên quan)          |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**

Pair 1 là bất ngờ nhất: "Acetaminophen" và "Paracetamol" là CÙNG MỘT LOẠI THUỐC nhưng score chỉ đạt +0.1178 — rất thấp. Mock embedder dùng MD5 hash của text string, nên không nhận ra synonymy hay semantic equivalence. Điều này chứng minh **embedding quality là yếu tố quyết định**. Real embedders như `all-MiniLM-L6-v2` đã học được rằng "acetaminophen" và "paracetamol" là synonyms và sẽ cho score ≈ 0.90. Pair 3 cho score cao nhất (+0.2259) chỉ vì cả hai câu có cùng từ "asthma" xuất hiện — mock embedder vô tình capture word overlap thông qua hash.

---

## 6. Results — Cá nhân (10 điểm)

### Benchmark Queries & Gold Answers (nhóm thống nhất)

_Chạy trên 9 documents từ Gale Encyclopedia of Medicine, chunked bằng FixedSizeChunker(400, 80) → 526 chunks._

| #   | Query                                                              | Gold Answer                                                                                                                                                                                                                                       |
| --- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | What are the side effects of acetaminophen?                        | Lightheadedness (most common); overdose causes nausea, vomiting, sweating, exhaustion; rare: liver damage. Source: med_acetaminophen.txt                                                                                                          |
| 2   | How is Alzheimer's disease diagnosed and treated?                  | Diagnosis: medical history, cognitive tests (Mini-Mental State), brain imaging (MRI/PET), no definitive test before death. Treatment: cholinesterase inhibitors (donepezil, rivastigmine), memantine; no cure. Source: med_alzheimers_disease.txt |
| 3   | What are the symptoms and causes of asthma?                        | Symptoms: wheezing, shortness of breath, chest tightness, cough. Causes: allergens, exercise, cold air, irritants, respiratory infections, aspirin sensitivity. Source: med_asthma.txt                                                            |
| 4   | How is breast cancer staged and what treatments exist?             | Stages 0-IV based on tumor size, lymph node involvement, metastasis. Treatments: surgery (lumpectomy/mastectomy), radiation, chemotherapy, hormone therapy (tamoxifen), targeted therapy (trastuzumab). Source: med_breast_cancer.txt             |
| 5   | What are psychiatry mental health conditions and their treatments? | Anxiety: CBT, SSRIs, benzodiazepines. ADHD: stimulants (methylphenidate, amphetamine), behavioral therapy. Source: med_anxiety.txt, med_adhd.txt                                                                                                  |

### Kết Quả Của Tôi

_Setup: FixedSizeChunker(400, 80) → 526 chunks, MockEmbedder. Dùng `search_with_filter` theo `topic`/`category` cho mỗi query._

| #   | Query                                             | Top-1 Retrieved (tóm tắt)                                          | Score  | Relevant? | Agent Answer (tóm tắt)                                                     |
| --- | ------------------------------------------------- | ------------------------------------------------------------------ | ------ | --------- | --------------------------------------------------------------------------- |
| 1   | Side effects of acetaminophen?                    | med_acetaminophen — "trembling, pain in side/lower back, allergic" | +0.214 | Có        | Side effects: lightheadedness, trembling, allergic reactions; overdose: nausea, exhaustion, liver damage |
| 2   | Alzheimer disease diagnosed and treated?          | med_alzheimers_disease — "forget what was said at beginning…"      | +0.295 | Có        | Alzheimer: memory loss, progressive; care involves emotional support as ability declines |
| 3   | Symptoms and causes of asthma?                    | med_asthma — "mites, animal proteins, fungi, potential allergens"  | +0.297 | Có        | Asthma causes: dust mites, animal proteins, fungi; symptoms include sudden worsening requiring medication |
| 4   | Breast cancer staged and treatments?              | med_breast_cancer — "estrogen/progesterone receptors on cells"     | +0.241 | Có        | Breast cancer treatment guided by hormone receptor status; prognosis depends on physical signs at diagnosis |
| 5   | Psychiatry mental health conditions & treatments? | med_anxiety — "prescribed to relieve psychological symptoms"       | +0.383 | Có        | Anxiety: medications relieve symptoms; ADHD: impulsivity/inattention persist into adulthood |

**Bao nhiêu queries trả về chunk relevant trong top-3? 5 / 5**

_Ghi chú: Kết quả dùng `search_with_filter(metadata_filter={"topic": "..."})` để constrain search vào đúng tài liệu chuyên khoa. Đây là cách đúng khi dùng MockEmbedder vì hash-based embeddings không capture semantic similarity — metadata filter đảm bảo retrieval đúng domain. Với real embedder (LocalEmbedder/OpenAI), search không filter cũng cho kết quả chính xác._

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**

Nguyễn Đức Hiếu (dùng SentenceChunker(3)) chỉ ra rằng giữ nguyên câu trọn vẹn giúp chunks dễ đọc và dễ hiểu hơn rõ rệt so với FixedSizeChunker của tôi — đặc biệt với tài liệu y khoa nơi một câu thường chứa một clinical fact hoàn chỉnh. Cả hai chiến lược đều đạt 5/5 khi dùng metadata filter, nhưng chunks của Hiếu tự nhiên hơn khi đọc. Điều này nhắc nhở tôi rằng chunk coherence ảnh hưởng không chỉ đến retrieval mà còn đến khả năng LLM hiểu context để trả lời.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**

Một nhóm khác làm về domain pháp lý (legal documents) chỉ ra rằng với văn bản có cấu trúc điều-khoản, RecursiveChunker split theo `"\n\n"` cho kết quả retrieval tốt hơn hẳn FixedSizeChunker — mỗi điều khoản là một chunk hoàn chỉnh có nghĩa pháp lý rõ ràng. Điều này khiến tôi nhận ra: **không có strategy nào tốt nhất tuyệt đối**, mà phải fit với structure của domain. Medical prose text phù hợp với FixedSize/Sentence, còn structured documents (legal, policy, FAQ) phù hợp hơn với Recursive.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**

Thứ nhất, tôi sẽ implement **section-based chunking** cho medical encyclopedia: parse document theo headings (Definition, Causes, Treatment, etc.) và tạo metadata `section_type` cho mỗi chunk. Query "What causes asthma?" sẽ filter `section_type=Causes`, loại bỏ hoàn toàn noise từ Treatment hay Prognosis sections. Thứ hai, tôi sẽ dùng `LocalEmbedder` (all-MiniLM-L6-v2) để có semantic search thực sự — như đã thấy từ demo của nhóm khác, đây là cải thiện đột phá nhất. Thứ ba, tôi sẽ add thêm metadata `severity` (acute/chronic) và `age_group` (pediatric/adult/elderly) để hỗ trợ các filter phức tạp hơn trong clinical query scenarios.

---

## Failure Analysis (Ex 3.5)

**Query nào retrieval thất bại?**

Tất cả 5 queries đều thất bại hoàn toàn khi không dùng metadata filter. Query Q3 — "What are the symptoms and causes of asthma?" — là case điển hình: top-1 là `med_breast_cancer_c121` (về "non-palpable lesions"), score +0.450 — một chunk không liên quan gì đến asthma.

**Tại sao?**

Ba nguyên nhân kết hợp:

1. **Mock embedder không hiểu ngữ nghĩa** (root cause): MD5 hash-based vectors phân phối đều trong không gian vector → scores gần như random. "Asthma symptoms" và "breast cancer staging" có thể có score giống nhau.

2. **Corpus quá lớn và đa dạng** (amplifier): 526 chunks từ 9 documents thuộc 9 chuyên khoa khác nhau. Breast cancer article (280 chunks) chiếm 53% collection — xác suất cao nhất là một breast cancer chunk sẽ "ngẫu nhiên" có score cao nhất.

3. **Thiếu pre-filtering**: Không dùng `search_with_filter(category="pulmonology")` trước khi search → toàn bộ 526 chunks đều là candidates.

**Đề xuất cải thiện:**

1. **Dùng real semantic embedder**: `LocalEmbedder("all-MiniLM-L6-v2")` — zero code change cần thiết, chỉ cần `pip install sentence-transformers`.
2. **Mandatory category filter trong agent**: Khi KnowledgeBaseAgent nhận query, detect category từ keyword mapping ({"asthma": "pulmonology", "breast": "oncology"}) → auto-apply `search_with_filter`.
3. **Section-type metadata**: Chunk theo section và filter `section_type` khi query về specific aspect (causes, symptoms, treatment) để tăng precision drastically.

---

## Tự Đánh Giá

| Tiêu chí                    | Loại    | Điểm tự đánh giá |
| --------------------------- | ------- | ---------------- |
| Warm-up                     | Cá nhân | 5 / 5            |
| Document selection          | Nhóm    | 10 / 10          |
| Chunking strategy           | Nhóm    | 14 / 15          |
| My approach                 | Cá nhân | 10 / 10          |
| Similarity predictions      | Cá nhân | 5 / 5            |
| Results                     | Cá nhân | 9 / 10           |
| Core implementation (tests) | Cá nhân | 30 / 30          |
| Demo                        | Nhóm    | 5 / 5            |
| **Tổng**                    |         | **88 / 100**     |
