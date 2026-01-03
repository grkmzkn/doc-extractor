"""
ADIM 3: EMBEDDING VE VECTOR STORE MODÜLÜ
========================================
Bu modül metin parçalarını vektörlere çevirir ve veritabanına kaydeder.

Embedding Nedir?
- Metni sayısal vektöre (örn: 384 veya 768 boyutlu dizi) çevirme
- Benzer anlamdaki metinler benzer vektörler üretir
- "Köpek" ve "Kedi" vektörleri "Araba"ya göre birbirine daha yakın

Vector Store Nedir?
- Vektörleri verimli şekilde saklayan veritabanı
- Similarity search (benzerlik araması) yapabilir
- ChromaDB: Yerel, ücretsiz ve kolay kurulum

HuggingFace Embedding (Ücretsiz):
- sentence-transformers kütüphanesi kullanılır
- Model bilgisayarınızda çalışır (API gerektirmez)
- all-MiniLM-L6-v2: Hızlı ve etkili (384 boyut)
- paraphrase-multilingual-MiniLM-L12-v2: Çok dilli (Türkçe dahil)

Nasıl Çalışır?
1. Her chunk → HuggingFace Embedding → 384/768 boyutlu vektör
2. Vektörler + metinler → ChromaDB'ye kaydet
3. Soru gelince → Soruyu vektöre çevir
4. En yakın vektörleri bul → İlgili metinleri döndür
"""

import os
from typing import List, Dict
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

# .env dosyasından ayarları yükle
load_dotenv()

class VectorStore:
    """Vector veritabanı yöneticisi."""
    
    def __init__(self, 
                 persist_directory: str = "./chroma_db",
                 collection_name: str = "pdf_docs",
                 model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Vector store'u başlat.
        
        Args:
            persist_directory: Veritabanının kaydedileceği klasör
            collection_name: Koleksiyon adı (tablo gibi düşünün)
            model_name: HuggingFace embedding modeli
                - paraphrase-multilingual-MiniLM-L12-v2: Çok dilli (Türkçe için önerilir)
                - all-MiniLM-L6-v2: Sadece İngilizce, daha hızlı
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        # HuggingFace embedding modeli (Ücretsiz ve yerel)
        print(f"📥 Embedding modeli yükleniyor: {model_name}")
        print("   (İlk seferde model indirilecek, birkaç dakika sürebilir)")
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},  # GPU için 'cuda' yazabilirsiniz
            encode_kwargs={'normalize_embeddings': True}
        )
        
        print(f"✅ Embedding modeli hazır")
        
        self.vectorstore = None
    
    def create_from_chunks(self, chunks: List[Dict]) -> None:
        """
        Chunk'lardan vector store oluştur.
        
        Args:
            chunks: Metin parçaları listesi
        """
        print("\n🧮 Embedding'ler oluşturuluyor...")
        print(f"   Model: HuggingFace (yerel)")
        print(f"   Parça sayısı: {len(chunks)}")
        
        # LangChain Document formatına çevir
        documents = [
            Document(
                page_content=chunk["content"],
                metadata=chunk["metadata"]
            )
            for chunk in chunks
        ]
        
        # ChromaDB'ye kaydet
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name
        )
        
        print(f"✅ Vector store oluşturuldu: {self.persist_directory}")
    
    def load_existing(self) -> bool:
        """
        Mevcut vector store'u yükle.
        
        Returns:
            Başarılı ise True
        """
        if os.path.exists(self.persist_directory):
            print(f"\n📂 Mevcut vector store yükleniyor: {self.persist_directory}")
            
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=self.collection_name
            )
            
            # Koleksiyondaki döküman sayısını kontrol et
            count = self.vectorstore._collection.count()
            print(f"✅ {count} döküman yüklendi")
            return True
        return False
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """
        Sorguya en benzer dökümanları bul.
        
        Args:
            query: Arama sorgusu
            k: Döndürülecek sonuç sayısı
            
        Returns:
            En benzer dökümanlar listesi
        """
        if not self.vectorstore:
            raise ValueError("Vector store yüklenmemiş!")
        
        print(f"\n🔍 Benzer içerikler aranıyor...")
        
        results = self.vectorstore.similarity_search(query, k=k)
        
        print(f"✅ {len(results)} ilgili parça bulundu")
        return results
    
    def similarity_search_with_score(self, query: str, k: int = 4) -> List[tuple]:
        """
        Sorguya en benzer dökümanları skorlarıyla birlikte bul.
        Skor ne kadar düşükse o kadar benzer (mesafe ölçümü).
        """
        if not self.vectorstore:
            raise ValueError("Vector store yüklenmemiş!")
        
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return results


# Test için
if __name__ == "__main__":
    print("✅ HuggingFace Embedding modülü hazır")
    print("   Model: paraphrase-multilingual-MiniLM-L12-v2 (Türkçe destekli)")
    print("   API anahtarı gerektirmez - tamamen ücretsiz!")