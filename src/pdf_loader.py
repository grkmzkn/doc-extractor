"""
ADIM 1: PDF YÜKLEME MODÜLÜ
==========================
Bu modül PDF dosyasını okur ve metin içeriğini çıkarır.

Nasıl çalışır:
1. PDF dosyasının yolunu alır
2. PyPDF2 kullanarak her sayfayı okur
3. Tüm sayfaların metnini birleştirir
4. Sayfa numarası bilgisini metadata olarak saklar
"""

from PyPDF2 import PdfReader
from typing import List, Dict
import os


def load_pdf(file_path: str) -> List[Dict]:
    """
    PDF dosyasını yükler ve sayfa sayfa metin çıkarır.
    
    Args:
        file_path: PDF dosyasının yolu
        
    Returns:
        Her sayfa için {content, metadata} içeren liste
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF dosyası bulunamadı: {file_path}")
    
    print(f"📄 PDF yükleniyor: {file_path}")
    
    reader = PdfReader(file_path)
    documents = []
    
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        
        if text.strip():  # Boş sayfaları atla
            documents.append({
                "content": text,
                "metadata": {
                    "source": file_path,
                    "page": page_num,
                    "total_pages": len(reader.pages)
                }
            })
    
    print(f"✅ {len(documents)} sayfa başarıyla yüklendi")
    return documents


if __name__ == "__main__":
    docs = load_pdf("brother_printer.pdf")
    for doc in docs[:2]:
        print(f"\n--- Sayfa {doc['metadata']['page']} ---")
        print(doc['content'][:500] + "...")