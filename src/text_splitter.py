"""
ADIM 2: METİN PARÇALAMA (CHUNKING) MODÜLÜ
=========================================
Bu modül uzun metinleri küçük, anlamlı parçalara böler.

Neden parçalama yapıyoruz?
1. LLM'lerin context limiti var (token sınırı)
2. Daha spesifik ve alakalı sonuçlar bulmak için
3. Embedding'lerin kalitesini artırmak için

Chunking Stratejileri:
- Sabit karakter sayısı (basit ama anlam bozabilir)
- Cümle bazlı (daha iyi ama yavaş)
- Recursive (önerilen - akıllı bölme)

Overlap (Örtüşme) neden önemli?
- Bir cümlenin ortasından bölünmesini önler
- Bağlamın kaybolmasını engeller
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict


def create_chunks(documents: List[Dict], 
                  chunk_size: int = 1000, 
                  chunk_overlap: int = 200) -> List[Dict]:
    """
    Belgeleri küçük parçalara böler.
    
    Args:
        documents: PDF'ten çıkarılan belgeler
        chunk_size: Her parçanın maksimum karakter sayısı
        chunk_overlap: Parçalar arası örtüşme miktarı
        
    Returns:
        Parçalanmış belge listesi
    """
    print(f"\n✂️ Metinler parçalanıyor...")
    print(f"   Parça boyutu: {chunk_size} karakter")
    print(f"   Örtüşme: {chunk_overlap} karakter")
    
    # Recursive splitter - akıllı bölme yapar
    # Önce paragraflardan, sonra cümlelerden, en son kelimelerden böler
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]  # Bölme önceliği
    )
    
    chunks = []
    
    for doc in documents:
        # Metni parçala
        text_chunks = text_splitter.split_text(doc["content"])
        
        # Her parça için metadata ekle
        for i, chunk in enumerate(text_chunks):
            chunks.append({
                "content": chunk,
                "metadata": {
                    **doc["metadata"],
                    "chunk_index": i,
                    "chunk_total": len(text_chunks)
                }
            })
    
    print(f"✅ Toplam {len(chunks)} parça oluşturuldu")
    
    # İstatistik göster
    avg_length = sum(len(c["content"]) for c in chunks) / len(chunks)
    print(f"   Ortalama parça uzunluğu: {avg_length:.0f} karakter")
    
    return chunks


# Görselleştirme için yardımcı fonksiyon
def show_chunk_preview(chunks: List[Dict], num_chunks: int = 3):
    """İlk birkaç parçayı önizleme olarak gösterir."""
    print("\n📋 Parça Önizlemesi:")
    print("=" * 50)
    
    for i, chunk in enumerate(chunks[:num_chunks]):
        print(f"\n[Parça {i+1}] Sayfa: {chunk['metadata']['page']}")
        print("-" * 50)
        preview = chunk["content"][:200].replace("\n", " ")
        print(f"{preview}...")


if __name__ == "__main__":
    test_docs = [
        {
            "content": "Bu bir test paragrafıdır. " * 100,
            "metadata": {"source": "test.pdf", "page": 1}
        }
    ]
    
    chunks = create_chunks(test_docs)
    show_chunk_preview(chunks)
