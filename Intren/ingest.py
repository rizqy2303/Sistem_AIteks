import os
import fitz  # PyMuPDF
from rapidocr_onnxruntime import RapidOCR
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOC_FOLDER = os.path.join(BASE_DIR, "docs")
DB_FOLDER = os.path.join(BASE_DIR, "db")
os.environ["OPENAI_API_KEY"] = "ISI_API_KEY_ANDA_DI_SINI"

def run_ingestion():
    engine = RapidOCR()
    all_docs = []

    if not os.path.exists(DOC_FOLDER):
        print(f"Error: Folder '{DOC_FOLDER}' tidak ditemukan.")
        return

    print("--- Memulai Proses OCR Mendalam (Ini mungkin memakan waktu) ---")

    for filename in os.listdir(DOC_FOLDER):
        if filename.endswith(".pdf"):
            file_path = os.path.join(DOC_FOLDER, filename)
            print(f"Memproses: {filename}...")
            
            try:
                pdf_doc = fitz.open(file_path)
                full_text = ""

                for page_num in range(len(pdf_doc)):
                    page = pdf_doc[page_num]
                    
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2)) 
                    img_bytes = pix.tobytes("png")
                    result, _ = engine(img_bytes)
                    
                    if result:
                        page_text = "\n".join([line[1] for line in result])
                        full_text += page_text + "\n"

                if full_text.strip():
                    new_doc = Document(
                        page_content=full_text,
                        metadata={"source": filename}
                    )
                    all_docs.append(new_doc)
                    print(f"Berhasil ekstrak {len(full_text)} karakter dari {filename}")
                else:
                    print(f"Peringatan: Tidak ada teks ditemukan di {filename}")

                pdf_doc.close()
            except Exception as e:
                print(f"Gagal memproses {filename}: {e}")

    if not all_docs:
        print("\n[STOP] Error: Tetap tidak ada teks yang terbaca. Cek kualitas scan PDF Anda.")
        return


    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    texts = text_splitter.split_documents(all_docs)
    print(f"\nTotal potongan teks (chunks): {len(texts)}")

    print("--- Menghitung Embedding & Membuat Database ---")
    embeddings = OpenAIEmbeddings()
    vector_db = Chroma.from_documents(
        documents=texts, 
        embedding=embeddings, 
        persist_directory=DB_FOLDER
    )
    vector_db.persist()
    print(f"\nSUKSES! Database 'Pengetahuan OBL' siap di: {DB_FOLDER}")

if __name__ == "__main__":
    run_ingestion()