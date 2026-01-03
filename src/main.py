"""
PDF RAG SİSTEMİ - ANA UYGULAMA
==============================

Bu uygulama PDF kullanım kılavuzları üzerinde soru-cevap yapmanızı sağlar.

Kullanım:
    python main.py

Akış:
    1. PDF dosyasını yükle
    2. Metni parçala
    3. Embedding oluştur ve vector store'a kaydet
    4. Terminal'den soru-cevap yap
"""

import os
import sys
from dotenv import load_dotenv

# .env dosyasını yükle
load_dotenv()

# Modülleri import et
from pdf_loader import load_pdf
from text_splitter import create_chunks, show_chunk_preview
from vector_store import VectorStore
from rag_chain import RAGChain


def print_banner():
    """Uygulama başlığını yazdır."""
    print("\n" + "=" * 60)
    print("📚 PDF RAG SİSTEMİ - Kullanım Kılavuzu Asistanı")
    print("   🔹 Embedding: HuggingFace (Yerel, Ücretsiz)")
    print("   🔹 LLM: Google Gemini 2.0 Flash")
    print("=" * 60)


def check_environment():
    """Ortam ayarlarını kontrol et."""
    google_api_key = os.getenv("GOOGLE_API_KEY")
    
    print("\n🔧 Ortam Kontrolü:")
    print("   ✅ HuggingFace Embedding: Yerel model (ücretsiz)")
    
    if google_api_key:
        print("   ✅ Google API Key: Bulundu")
        return True
    else:
        print("   ❌ Google API Key: Bulunamadı!")
        print("\n   Çözüm:")
        print("   1. https://aistudio.google.com/apikey adresine gidin")
        print("   2. Ücretsiz API key oluşturun")
        print("   3. .env dosyasına ekleyin: GOOGLE_API_KEY=your-key")
        sys.exit(1)


def process_pdf(pdf_path: str, force_reprocess: bool = False) -> VectorStore:
    """
    PDF'i işle ve vector store oluştur.
    
    Args:
        pdf_path: PDF dosyasının yolu
        force_reprocess: Mevcut DB'yi yoksay ve yeniden işle
    """
    # Vector store klasörünü PDF adına göre oluştur
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    db_path = f"./chroma_db_{pdf_name}"
    
    vector_store = VectorStore(
        persist_directory=db_path,
        collection_name=pdf_name
    )
    
    # Mevcut DB varsa yükle
    if not force_reprocess and vector_store.load_existing():
        print("💡 Mevcut vektör veritabanı kullanılıyor")
        return vector_store
    
    # Yeni işleme
    print("\n📊 PDF işleme başlıyor...")
    
    # Adım 1: PDF'i yükle
    documents = load_pdf(pdf_path)
    
    # Adım 2: Metni parçala
    chunks = create_chunks(
        documents,
        chunk_size=1000,    # Her parça max 1000 karakter
        chunk_overlap=200   # Parçalar arası 200 karakter örtüşme
    )
    
    # Parça önizlemesi
    show_chunk_preview(chunks, num_chunks=2)
    
    # Adım 3: Vector store oluştur
    vector_store.create_from_chunks(chunks)
    
    return vector_store


def interactive_qa(rag_chain: RAGChain):
    """Terminal'de interaktif soru-cevap döngüsü."""
    print("\n" + "=" * 60)
    print("💬 SORU-CEVAP MODU")
    print("=" * 60)
    print("Sorularınızı yazın. Çıkmak için 'q' veya 'çık' yazın.")
    print("-" * 60)
    
    while True:
        try:
            # Kullanıcıdan soru al
            question = input("\n🙋 Soru: ").strip()
            
            # Çıkış kontrolü
            if question.lower() in ['q', 'quit', 'exit', 'çık', 'çıkış']:
                print("\n👋 Görüşmek üzere!")
                break
            
            # Boş soru kontrolü
            if not question:
                print("⚠️  Lütfen bir soru yazın")
                continue
            
            # Soruyu cevapla
            rag_chain.ask(question, k=4, show_sources=True)
            
        except KeyboardInterrupt:
            print("\n\n👋 Görüşmek üzere!")
            break


def main():
    """Ana fonksiyon."""
    print_banner()
    
    # Ortam kontrolü
    check_environment()
    
    # PDF dosya yolunu ayarla
    # 🔧 BURAYA PDF DOSYANIZIN YOLUNU YAZIN
    PDF_PATH = "brother_printer.pdf"  # Örnek: "manuals/kullanim_kilavuzu.pdf"
    
    # PDF varlık kontrolü
    if not os.path.exists(PDF_PATH):
        print(f"\n⚠️  HATA: PDF dosyası bulunamadı: {PDF_PATH}")
        print("\n   Çözüm:")
        print("   1. PDF dosyasını proje klasörüne koyun")
        print("   2. main.py'daki PDF_PATH değişkenini güncelleyin")
        print(f"\n   Mevcut çalışma dizini: {os.getcwd()}")
        
        # Mevcut PDF'leri listele
        pdfs = [f for f in os.listdir('.') if f.endswith('.pdf')]
        if pdfs:
            print(f"\n   Bulunan PDF dosyaları:")
            for pdf in pdfs:
                print(f"   - {pdf}")
        
        sys.exit(1)
    
    # PDF'i işle
    vector_store = process_pdf(PDF_PATH)
    
    # RAG chain oluştur (Google Gemini)
    rag_chain = RAGChain(
        vector_store=vector_store,
        model_name="gemini-2.5-flash"  # Ücretsiz tier: 15 req/min, 1500 req/day
    )
    
    # Soru-cevap döngüsü
    interactive_qa(rag_chain)


if __name__ == "__main__":
    main()
