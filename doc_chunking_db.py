from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import tempfile

documents_text = [
        """Remote Work Policy: Employees can work from home up to 3 days per week.
        VPN access required. Core hours 10 AM - 3 PM local time. Manager approval needed.""",

        """Office Benefits: Free lunch on Tuesdays and Thursdays. Gym membership reimbursement
        up to $50/month. Annual learning budget of $2000 for courses and conferences.""",

        """Vacation Policy: 15 days PTO for first year, 20 days after 2 years.
        Sick leave separate - 10 days per year. Holidays follow local calendar.""",

        """Security Guidelines: Two-factor authentication required for all accounts.
        Password changes every 90 days. No sharing of credentials. Report incidents immediately.""",

        """Dress Code: Business casual Monday-Thursday. Casual Fridays allow jeans.
        Client meetings require business formal. Work from home has no dress requirements."""
        ]
doc_objects = []

#make objects with metadata
for i, text in enumerate (documents_text):
    single_doc = Document(
        metadata = {
            "id": i,
            "policy-name": f"policy_number_{i+1}",
            "type": "policy"
        },
        page_content = text
    )
    doc_objects.append(single_doc)


#split obj if too long, metadta stays same
textsplitter = RecursiveCharacterTextSplitter(
    chunk_size = 200,
    chunk_overlap = 50
)

chunks = textsplitter.split_documents(doc_objects)

#create embedding model and use it to store in vector database
embed = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# For temporary directory and deletion
# import tempfile, shutil
# temp_dir = tempfile.mkdtemp()
# persist_directory="./chroma_db",
# shutil.rmtree(temp_dir, ignore_errors=True)


vectorstore = Chroma.from_documents(
    documents= chunks,
    embedding = embed,
    persist_directory="./chroma_db", #permanent file
    collection_name= "vector_test"
    )

test_query = "Can i work at 11 Am remotely?"

result = vectorstore.similarity_search(test_query,k=1)

print (result[0].page_content)