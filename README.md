# PDF RAG Sistemi - Kullanım Kılavuzu Asistanı

PDF belgelerinden soru-cevap yapabilen bir RAG (Retrieval-Augmented Generation) sistemi.

**🔹 Embedding:** HuggingFace (Yerel, Ücretsiz)  
**🔹 LLM:** Google Gemini 2.0 Flash (Ücretsiz Tier)

## 🏗️ Mimari

```
┌─────────────────────────────────────────────────────────────────┐
│                    RAG PIPELINE (Hybrid)                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. PDF YÜKLEME          2. CHUNKING           3. EMBEDDING     │
│  ┌─────────┐             ┌─────────────┐        ┌─────────────┐ │
│  │  PDF    │ ──────────► │  Chunk 1    │ ─────► │  Vector 1   │ │
│  │ Belgesi │   PyPDF2    │  Chunk 2    │        │  Vector 2   │ │
│  └─────────┘             │  ...        │        │  ...        │ │
│                          └─────────────┘        └──────┬──────┘ │
│                           LangChain               HuggingFace   │
│                                                 (Yerel/Ücretsiz)│
│                                                        ▼        │
│  6. CEVAP ÜRET           5. RETRIEVAL          4. VECTOR DB     │
│  ┌─────────────┐         ┌─────────────┐        ┌─────────────┐ │
│  │   Google    │ ◄────── │  Top K      │ ◄───── │  ChromaDB   │ │
│  │Gemini Flash │         │  Sonuç      │        │  (Lokal)    │ │
│  └─────────────┘         └─────────────┘        └─────────────┘ │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## 📁 Proje Yapısı

```
doc-extractor/
├── main.py                 # Ana uygulama
├── requirements.txt        # Python bağımlılıkları
├── .env                    # API anahtarları (oluşturmanız gerekir)
├── .env.example           # Örnek .env dosyası
├── src/
│   ├── __init__.py
│   ├── pdf_loader.py      # PDF yükleme modülü
│   ├── text_splitter.py   # Metin parçalama modülü
│   ├── vector_store.py    # HuggingFace Embedding & ChromaDB
│   └── rag_chain.py       # Google Gemini soru-cevap modülü
└── chroma_db_*/           # Vector veritabanı (otomatik oluşur)
```

## 🚀 Kurulum

### 1. Bağımlılıkları yükleyin
```bash
pip install -r requirements.txt
```

### 2. Google API Key alın (Ücretsiz)
1. https://aistudio.google.com/apikey adresine gidin
2. "Create API Key" butonuna tıklayın
3. API anahtarını kopyalayın

### 3. `.env` dosyası oluşturun
```bash
GOOGLE_API_KEY=your-google-api-key-here
```

### 4. PDF dosyanızı ekleyin
- PDF dosyasını proje klasörüne koyun
- `main.py` içindeki `PDF_PATH` değişkenini güncelleyin

### 5. Uygulamayı çalıştırın
```bash
python main.py
```

## 💡 Kullanım

1. Uygulama başladığında PDF otomatik işlenir
2. Terminal'de sorularınızı yazın
3. Sistem PDF içeriğine göre cevap verir
4. Çıkmak için `q` veya `çık` yazın

### Örnek Çıktı
```
============================================================
📚 PDF RAG SİSTEMİ - Kullanım Kılavuzu Asistanı
   🔹 Embedding: HuggingFace (Yerel, Ücretsiz)
   🔹 LLM: Google Gemini 2.0 Flash
============================================================

🔧 Ortam Kontrolü:
   ✅ HuggingFace Embedding: Yerel model (ücretsiz)
   ✅ Google API Key: Bulundu

💬 SORU-CEVAP MODU
============================================================
Sorularınızı yazın. Çıkmak için 'q' veya 'çık' yazın.

🙋 Soru: Yazıcıyı nasıl kurarım?

💭 Gemini cevap oluşturuyor...

============================================================
💡 CEVAP:
============================================================
Yazıcıyı kurmak için şu adımları izleyin...

📚 KAYNAKLAR:
   1. Sayfa 5
   2. Sayfa 6
```

## ⚙️ Ayarlar

### Chunk Boyutu
`main.py` içinde:
```python
chunks = create_chunks(
    documents,
    chunk_size=1000,    # Parça boyutu (karakter)
    chunk_overlap=200   # Örtüşme miktarı
)
```

### Model Seçimi
```python
rag_chain = RAGChain(
    vector_store=vector_store,
    model_name="gemini-2.0-flash"  # Önerilen (hızlı ve ücretsiz)
    # Alternatifler: "gemini-1.5-pro", "gemini-1.5-flash"
)
```

### Embedding Modeli
`src/vector_store.py` içinde:
```python
# Türkçe için önerilen (çok dilli model)
model_name="paraphrase-multilingual-MiniLM-L12-v2"

# Sadece İngilizce için (daha hızlı)
model_name="all-MiniLM-L6-v2"
```

## 📖 Modül Açıklamaları

### pdf_loader.py
- PDF dosyasını okur (PyPDF2)
- Her sayfayı ayrı döküman olarak çıkarır
- Sayfa metadata'sını korur

### text_splitter.py
- Uzun metinleri küçük parçalara böler
- Recursive splitting: Paragraf → Cümle → Kelime
- Overlap ile bağlam kaybını önler

### vector_store.py
- **HuggingFace Embedding** kullanır (yerel, ücretsiz)
- `paraphrase-multilingual-MiniLM-L12-v2` modeli (Türkçe destekli)
- ChromaDB ile vektörleri saklar
- Similarity search yapar

### rag_chain.py
- İlgili içerikleri bulur (retrieval)
- **Google Gemini 2.0 Flash** ile cevap üretir
- Kaynak sayfalarını gösterir

## 💰 Maliyet

| Bileşen | Maliyet |
|---------|---------|
| HuggingFace Embedding | **Ücretsiz** (yerel) |
| ChromaDB | **Ücretsiz** (yerel) |
| Google Gemini 2.0 Flash | **Ücretsiz tier** |

### Gemini Ücretsiz Limitler
- 15 istek/dakika
- 1.500 istek/gün
- 1 milyon token/dakika

## 🔧 Sorun Giderme

### "Google API Key bulunamadı"
- `.env` dosyasının proje klasöründe olduğundan emin olun
- API anahtarının `GOOGLE_API_KEY=` formatında olduğunu kontrol edin
- Dosyayı kaydettikten sonra uygulamayı yeniden başlatın

### "PDF not found"
- PDF yolunun doğru olduğundan emin olun
- `main.py`'daki `PDF_PATH` değişkenini kontrol edin
- Dosya adında Türkçe karakter varsa dikkat edin

### "Model yüklenirken hata"
- İlk çalıştırmada HuggingFace modeli indirilir (~100MB)
- İnternet bağlantınızı kontrol edin
- Disk alanınızın yeterli olduğundan emin olun

### Yavaş işleme
- İlk çalıştırmada embedding modeli indirilir (birkaç dakika)
- Sonraki çalıştırmalarda mevcut vector DB kullanılır (hızlı)
- GPU varsa `vector_store.py`'da `device='cuda'` yapabilirsiniz

## 📚 Teknolojiler

- **Python 3.10+**
- **LangChain** - Metin parçalama
- **PyPDF2** - PDF okuma
- **HuggingFace Transformers** - Embedding (sentence-transformers)
- **ChromaDB** - Vector veritabanı
- **Google Generative AI** - Gemini LLM
