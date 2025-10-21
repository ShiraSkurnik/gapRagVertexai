"""
Simple Vertex AI RAG implementation without agents.
Creates a corpus, adds data, and performs queries.
"""

import re
import logging
from typing import List, Dict, Any
from vertexai import rag
import os
os.environ["http_proxy"] = "http://10.20.14.35:8080"
os.environ["https_proxy"] = "http://10.20.14.35:8080"

# Configuration constants
DEFAULT_EMBEDDING_MODEL = "publishers/google/models/text-embedding-005"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_EMBEDDING_REQUESTS_PER_MIN = 1000
DEFAULT_TOP_K = 5
DEFAULT_DISTANCE_THRESHOLD = 0.7

# Fixed data source
# FIXED_DATA_URI = "gs://gapmaanim-rag-data/phn.txt" #HEB
FIXED_DATA_URI = "gs://gapmaanim-rag-data/Physics.txt" #ENG

class SimpleRAG:
    def __init__(self, project_id: str, location: str = "europe-west4"):
        """
        Initialize the SimpleRAG instance.
        
        Args:
            project_id (str): Google Cloud project ID
            location (str): Google Cloud region
        """
        self.project_id = project_id
        self.location = location
        self.corpus_resource_name = None
        
    def create_corpus(self, corpus_name: str) -> Dict[str, Any]:
        """
        Create a new Vertex AI RAG corpus or use existing one.
        
        Args:
            corpus_name (str): Name for the new corpus
            
        Returns:
            dict: Status information about the operation
        """
        try:
            # Clean corpus name for use as display name
            display_name = re.sub(r"[^a-zA-Z0-9_-]", "_", corpus_name)
            
            # First, try to find existing corpus
            existing_corpus = self._find_existing_corpus(display_name)
            if existing_corpus:
                self.corpus_resource_name = existing_corpus
                return {
                    "status": "info",
                    "message": f"Using existing corpus '{corpus_name}'",
                    "corpus_name": existing_corpus,
                    "display_name": display_name,
                    "corpus_created": False,
                }
            
            # Configure embedding model
            embedding_model_config = rag.RagEmbeddingModelConfig(
                vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
                    publisher_model=DEFAULT_EMBEDDING_MODEL
                )
            )
            
            # Create the corpus
            rag_corpus = rag.create_corpus(
                display_name=display_name,
                backend_config=rag.RagVectorDbConfig(
                    rag_embedding_model_config=embedding_model_config
                ),
            )
            
            # Store the resource name for future operations
            self.corpus_resource_name = rag_corpus.name
            
            return {
                "status": "success",
                "message": f"Successfully created corpus '{corpus_name}'",
                "corpus_name": rag_corpus.name,
                "display_name": rag_corpus.display_name,
                "corpus_created": True,
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Error creating corpus: {str(e)}",
                "corpus_name": corpus_name,
                "corpus_created": False,
            }
    
    def _find_existing_corpus(self, display_name: str) -> str:
        """
        Find existing corpus by display name.
        
        Args:
            display_name (str): The display name to search for
            
        Returns:
            str: Corpus resource name if found, None otherwise
        """
        try:
            corpora = rag.list_corpora()
            for corpus in corpora:
                if hasattr(corpus, 'display_name') and corpus.display_name == display_name:
                    return corpus.name
        except Exception as e:
            print(f"Warning: Could not check existing corpora: {e}")
        
        return None
    
    def add_data(self, data_uri: str = None) -> Dict[str, Any]:
        """
        Add data to the RAG corpus.
        
        Args:
            data_uri (str): URI of the data source. If None, uses FIXED_DATA_URI
            
        Returns:
            dict: Information about the added data and status
        """
        if not self.corpus_resource_name:
            return {
                "status": "error",
                "message": "No corpus available. Please create a corpus first.",
                "data_uri": data_uri or FIXED_DATA_URI,
            }
        
        # Use fixed URI if none provided
        uri = data_uri or FIXED_DATA_URI
        
        try:
            # Set up chunking configuration
            transformation_config = rag.TransformationConfig(
                chunking_config=rag.ChunkingConfig(
                    chunk_size=DEFAULT_CHUNK_SIZE,
                    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                ),
            )
            
            # Import files to the corpus
            import_result = rag.import_files(
                self.corpus_resource_name,
                [uri],
                transformation_config=transformation_config,
                max_embedding_requests_per_min=DEFAULT_EMBEDDING_REQUESTS_PER_MIN,
            )
            
            return {
                "status": "success",
                "message": f"Successfully added file to corpus",
                "files_added": import_result.imported_rag_files_count,
                "data_uri": uri,
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Error adding data to corpus: {str(e)}",
                "data_uri": uri,
            }
    
    def query(self, query_text: str) -> Dict[str, Any]:
        """
        Query the RAG corpus and return relevant information.
        
        Args:
            query_text (str): The text query to search for
            
        Returns:
            dict: The query results and status
        """
        if not self.corpus_resource_name:
            return {
                "status": "error",
                "message": "No corpus available. Please create a corpus first.",
                "query": query_text,
            }
        
        try:
            # Configure retrieval parameters
            rag_retrieval_config = rag.RagRetrievalConfig(
                top_k=DEFAULT_TOP_K,
                filter=rag.Filter(vector_distance_threshold=DEFAULT_DISTANCE_THRESHOLD),
            )
            
            # Perform the query
            print(f"Performing retrieval query: '{query_text}'")
            response = rag.retrieval_query(
                rag_resources=[
                    rag.RagResource(
                        rag_corpus=self.corpus_resource_name,
                    )
                ],
                text=query_text,
                rag_retrieval_config=rag_retrieval_config,
            )
            
            # Process the response into a more usable format
            results = []
            if hasattr(response, "contexts") and response.contexts:
                for ctx_group in response.contexts.contexts:
                    result = {
                        "source_uri": (
                            ctx_group.source_uri if hasattr(ctx_group, "source_uri") else ""
                        ),
                        "source_name": (
                            ctx_group.source_display_name
                            if hasattr(ctx_group, "source_display_name")
                            else ""
                        ),
                        "text": ctx_group.text if hasattr(ctx_group, "text") else "",
                        "score": ctx_group.score if hasattr(ctx_group, "score") else 0.0,
                    }
                    results.append(result)
            
            # If we didn't find any results
            if not results:
                return {
                    "status": "warning",
                    "message": f"No results found for query: '{query_text}'",
                    "query": query_text,
                    "results": [],
                    "results_count": 0,
                }
            
            return {
                "status": "success",
                "message": f"Successfully queried corpus",
                "query": query_text,
                "results": results,
                "results_count": len(results),
            }
            
        except Exception as e:
            error_msg = f"Error querying corpus: {str(e)}"
            logging.error(error_msg)
            return {
                "status": "error",
                "message": error_msg,
                "query": query_text,
            }


def main():
    """
    Example usage of the SimpleRAG class.
    """
    # Initialize the RAG system
    rag_system = SimpleRAG(project_id="gapmaanim")
    
    # Step 1: Create a corpus (or use existing)
    print("Creating/finding corpus...")
    create_result = rag_system.create_corpus("my-simple-corpus-eng")
    print(f"Create result: {create_result}")
    
    if create_result["status"] == "error":
        print("Failed to create/find corpus. Exiting.")
        return
    
    # Step 2: Add data to the corpus (only if corpus was newly created)
    if create_result["corpus_created"]:
        print("\nAdding data to new corpus...")
        add_result = rag_system.add_data()  # Uses FIXED_DATA_URI
        print(f"Add data result: {add_result}")
        
        if add_result["status"] != "success":
            print("Failed to add data. Exiting.")
            return
    else:
        print("\nUsing existing corpus - skipping data upload")
    
    # Step 3: Query the corpus
    print("\nQuerying corpus...")
    query_result = rag_system.query("What is Nuclear Physics: Fission and Fusion?")
    print(f"Query result: {query_result}")
    
    # Print the results in a readable format
    if query_result["status"] == "success" and query_result["results"]:
        print("\n=== SEARCH RESULTS ===")
        for i, result in enumerate(query_result["results"], 1):
            print(f"\nResult {i}:")
            print(f"Score: {result['score']:.4f}")
            print(f"Source: {result['source_name'] or result['source_uri']}")
            print(f"Text: {result['text'][:200]}...")  # First 200 characters


if __name__ == "__main__":
    main()