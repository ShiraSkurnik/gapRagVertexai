# work, metadata to one for all docs (source) check rag without llm': bad :(

import os
import json
import logging
from typing import List, Dict, Any, Optional
import tempfile
from vertexai import rag
from vertexai.generative_models import GenerativeModel, Tool
import vertexai
from google.cloud import storage
os.environ["http_proxy"] = "http://10.20.14.35:8080"
os.environ["https_proxy"] = "http://10.20.14.35:8080"

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def initialize_vertex_ai(project_id: str, region: str):
    """Initialize Vertex AI with the given project and region."""
    try:
        logger.info(f"Initializing Vertex AI with project: {project_id}, region: {region}")
        vertexai.init(project=project_id, location=region)
        logger.info("Vertex AI initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Vertex AI: {str(e)}")
        print(f"Error initializing Vertex AI: {str(e)}")
        raise

def create_embedding_model_config():
    """Create RAG embedding model configuration."""
    try:
        logger.info("Creating RAG embedding model configuration")
        embedding_model_config = rag.RagEmbeddingModelConfig(
            vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
                publisher_model="publishers/google/models/text-embedding-005"
            )
        )
        logger.info("RAG embedding model configuration created successfully")
        return embedding_model_config
    except Exception as e:
        logger.error(f"Failed to create embedding model configuration: {str(e)}")
        print(f"Error creating embedding model configuration: {str(e)}")
        raise

def get_or_create_rag_corpus(display_name: str, embedding_model_config):
    """Check if RAG corpus exists, create new one if it doesn't."""
    try:
        logger.info(f"Checking if RAG corpus with display name '{display_name}' already exists")
        # Check if corpus already exists
        existing_corpora = rag.list_corpora()
        rag_corpus = None
        
        for corpus in existing_corpora:
            if corpus.display_name == display_name:
                rag_corpus = corpus
                logger.info(f"Found existing RAG corpus: {rag_corpus.name}")
                print(f"Using existing RAG corpus: {display_name}")
                break
        
        # Create new corpus if it doesn't exist
        if rag_corpus is None:
            logger.info(f"Creating new RAG corpus with display name: {display_name}")
            rag_corpus = rag.create_corpus(
                display_name=display_name,
                backend_config=rag.RagVectorDbConfig(
                    rag_embedding_model_config=embedding_model_config
                ),
            )
            logger.info(f"RAG corpus created successfully with name: {rag_corpus.name}")
            print(f"Created new RAG corpus: {display_name}")
            
        return rag_corpus
        
    except Exception as e:
        logger.error(f"Failed to check/create RAG corpus: {str(e)}")
        print(f"Error checking/creating RAG corpus: {str(e)}")
        raise

def import_new_files_to_corpus(corpus_name: str, file_paths: list, chunk_size: int = 512, chunk_overlap: int = 100):
    """Import files to the RAG corpus if they don't already exist."""
    try:
        # Check existing files first - convert pager to list
        existing_files_pager = rag.list_files(corpus_name=corpus_name)
        existing_files = list(existing_files_pager)
        
        # Print existing files information
        print(f"\n📁 Found {len(existing_files)} existing files in corpus:")
        existing_sources = set()
        
        if existing_files:
            for i, file in enumerate(existing_files, 1):
                print(f"  {i}. {file.display_name} (ID: {file.name})")
                
                # Get source information from the correct attributes
                source_info = "Unknown source"
                file_source = None
                
                try:
                    if hasattr(file, 'google_drive_source') and file.google_drive_source:
                        # Extract the file ID from google_drive_source for comparison
                        file_source = str(file.google_drive_source)
                        source_info = f"Google Drive: {file_source}"
                        existing_sources.add(file_source)
                    elif hasattr(file, 'gcs_source') and file.gcs_source:
                        file_source = str(file.gcs_source)
                        source_info = f"GCS: {file_source}"
                        existing_sources.add(file_source)
                    elif hasattr(file, 'direct_upload_source') and file.direct_upload_source:
                        file_source = str(file.direct_upload_source)
                        source_info = f"Direct upload: {file_source}"
                        existing_sources.add(file_source)
                except Exception as e:
                    logger.warning(f"Could not extract source from file {file.display_name}: {e}")
                
                print(f"     📎 {source_info}")
                if hasattr(file, 'create_time'):
                    print(f"     ⏰ Created: {file.create_time}")
        else:
            print("  (No existing files)")
        
        # Show what we're trying to import
        print(f"\n📥 Files we want to import:")
        for i, path in enumerate(file_paths, 1):
            print(f"  {i}. {path}")
        
        # Check for duplicates by comparing Google Drive file IDs
        files_to_import = []
        for path in file_paths:
            is_duplicate = False
            
            # Extract file ID from Google Drive URL
            if 'drive.google.com' in path and '/d/' in path:
                try:
                    file_id = path.split('/d/')[1].split('/')[0]
                    print(f"  🔍 Extracted file ID: {file_id} from {path}")
                    
                    # Check if this file ID exists in any of the existing sources
                    for existing_source in existing_sources:
                        if file_id in existing_source:
                            print(f"  ⚠️  Duplicate found! File ID {file_id} already exists")
                            is_duplicate = True
                            break
                except Exception as e:
                    logger.warning(f"Could not extract file ID from {path}: {e}")
            
            if not is_duplicate:
                files_to_import.append(path)
        
        print(f"\n📊 Summary:")
        print(f"  • Total files requested: {len(file_paths)}")
        print(f"  • Already in corpus: {len(file_paths) - len(files_to_import)}")
        print(f"  • New files to import: {len(files_to_import)}")
        
        if not files_to_import:
            logger.info("All files already exist in corpus, skipping import")
            print("✅ All files already imported, skipping...")
            return
        
        logger.info(f"Importing {len(files_to_import)} new files to RAG corpus")
        print(f"🚀 Starting import of {len(files_to_import)} new files...")
        
        # Continue with the actual import logic...
        rag.import_files(
            corpus_name,
            files_to_import,
            transformation_config=rag.TransformationConfig(
                chunking_config=rag.ChunkingConfig(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                ),
            ),
            max_embedding_requests_per_min=1000,
        )
        logger.info("New files imported successfully to RAG corpus")
        print("✅ Import completed!")

    except Exception as e:
        logger.error(f"Failed to import files to RAG corpus: {str(e)}")
        print(f"Error importing files: {str(e)}")
        raise

def create_rag_retrieval_config(
    top_k: int = 3, 
    distance_threshold: float = 0.5,
    metadata_filter: Optional[Dict[str, Any]] = None
):
    """Create RAG retrieval configuration with optional metadata filtering."""
    try:
        logger.info("Setting up RAG retrieval configuration")
        
        # Create base filter with distance threshold
        filter_config = rag.Filter(vector_distance_threshold=distance_threshold)
        
        # Add metadata filter if provided
        if metadata_filter:
            logger.info(f"Adding metadata filter: {metadata_filter}")
            # For Vertex AI RAG, metadata filtering is done through numerical constraints
            # We need to use a different approach - filter by file IDs or use string matching
            # Since direct metadata filtering may not be available, we'll handle this differently
            print(f"⚠️ Note: Direct metadata filtering applied at query level")
        
        rag_retrieval_config = rag.RagRetrievalConfig(
            top_k=top_k,
            filter=filter_config,
        )
        logger.info("RAG retrieval configuration created successfully")
        return rag_retrieval_config
    except Exception as e:
        logger.error(f"Failed to create RAG retrieval configuration: {str(e)}")
        print(f"Error creating RAG retrieval configuration: {str(e)}")
        raise

def get_files_by_source(corpus_name: str, source_name: str) -> List[str]:
    """Get file IDs from corpus that match the source name."""
    try:
        logger.info(f"Getting files for source: {source_name}")
        existing_files_pager = rag.list_files(corpus_name=corpus_name)
        existing_files = list(existing_files_pager)
        
        matching_file_ids = []
        for file in existing_files:
            # Check if the file's display name or source contains our source name
            file_matches = False
            
            # Check display name
            if source_name.lower() in file.display_name.lower():
                file_matches = True
            
            # Check metadata if available (this might not be directly accessible)
            # We'll rely on filename patterns for now
            
            if file_matches:
                # Extract the file ID from the file name
                file_id = file.name.split('/')[-1]  # Get the last part after the last '/'
                matching_file_ids.append(file_id)
                print(f"  ✅ Found matching file: {file.display_name} (ID: {file_id})")
        
        logger.info(f"Found {len(matching_file_ids)} files matching source: {source_name}")
        return matching_file_ids
        
    except Exception as e:
        logger.error(f"Failed to get files by source: {str(e)}")
        print(f"Error getting files by source: {str(e)}")
        return []

def perform_direct_retrieval(rag_corpus, query_text: str, rag_retrieval_config, file_ids: Optional[List[str]] = None):
    """Perform direct context retrieval with optional file filtering."""
    try:
        logger.info("Performing direct context retrieval")
        
        rag_resource = rag.RagResource(rag_corpus=rag_corpus.name)
        
        # Add file IDs filter if provided
        if file_ids:
            logger.info(f"Filtering by {len(file_ids)} specific files")
            rag_resource.rag_file_ids = file_ids
        
        response = rag.retrieval_query(
            rag_resources=[rag_resource],
            text=query_text,
            rag_retrieval_config=rag_retrieval_config,
        )
        logger.info("Direct context retrieval completed successfully")
        return response
    except Exception as e:
        logger.error(f"Failed to perform direct context retrieval: {str(e)}")
        print(f"Error in direct context retrieval: {str(e)}")
        raise
    """Perform direct context retrieval."""
    try:
        logger.info("Performing direct context retrieval")
        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(
                    rag_corpus=rag_corpus.name,
                    # Optional: supply IDs from `rag.list_files()`.
                    # rag_file_ids=["rag-file-1", "rag-file-2", ...],
                )
            ],
            text=query_text,
            rag_retrieval_config=rag_retrieval_config,
        )
        logger.info("Direct context retrieval completed successfully")
        return response
    except Exception as e:
        logger.error(f"Failed to perform direct context retrieval: {str(e)}")
        print(f"Error in direct context retrieval: {str(e)}")
        raise

def create_rag_retrieval_tool(rag_corpus, rag_retrieval_config, file_ids: Optional[List[str]] = None):
    """Create a RAG retrieval tool with optional file filtering."""
    try:
        logger.info("Creating RAG retrieval tool")
        
        rag_resource = rag.RagResource(rag_corpus=rag_corpus.name)
        
        # Add file IDs filter if provided
        if file_ids:
            logger.info(f"Creating tool with {len(file_ids)} specific files")
            rag_resource.rag_file_ids = file_ids
        
        rag_retrieval_tool = Tool.from_retrieval(
            retrieval=rag.Retrieval(
                source=rag.VertexRagStore(
                    rag_resources=[rag_resource],
                    rag_retrieval_config=rag_retrieval_config,
                ),
            )
        )
        logger.info("RAG retrieval tool created successfully")
        return rag_retrieval_tool
    except Exception as e:
        logger.error(f"Failed to create RAG retrieval tool: {str(e)}")
        print(f"Error creating RAG retrieval tool: {str(e)}")
        raise

def create_rag_model(model_name: str, rag_retrieval_tool):
    """Create a Gemini model instance with RAG retrieval tool."""
    try:
        logger.info("Creating Gemini model instance")
        rag_model = GenerativeModel(
            model_name=model_name, tools=[rag_retrieval_tool]
        )
        logger.info("Gemini model instance created successfully")
        return rag_model
    except Exception as e:
        logger.error(f"Failed to create Gemini model instance: {str(e)}")
        print(f"Error creating Gemini model: {str(e)}")
        raise

def generate_rag_content(rag_model, query_text: str):
    """Generate content using RAG-enhanced model."""
    try:
        logger.info("Generating content with RAG-enhanced model")
        response = rag_model.generate_content(query_text)
        logger.info("Content generated successfully")
        return response
    except Exception as e:
        logger.error(f"Failed to generate content: {str(e)}")
        print(f"Error generating content: {str(e)}")
        raise

def upload_json_to_gcs_and_import_to_rag(
    corpus_name: str, 
    json_file_path: str, 
    project_id: str,
    bucket_name: str,
    source_name: Optional[str] = None,
    chunk_size: int = 512, 
    chunk_overlap: int = 100
):
    """
    Upload local JSON file to Google Cloud Storage and then import to RAG corpus.
    
    Args:
        corpus_name: Name of the RAG corpus
        json_file_path: Path to local JSON file (e.g., "files/data.json")
        project_id: Google Cloud project ID
        bucket_name: GCS bucket name (will be created if doesn't exist)
        source_name: Custom source name for identification (will be included in filename)
        chunk_size: Size of text chunks for RAG processing
        chunk_overlap: Overlap between chunks
    """
    try:
        logger.info(f"Processing local JSON file: {json_file_path}")
        
        # Check if file exists
        if not os.path.exists(json_file_path):
            raise FileNotFoundError(f"JSON file not found: {json_file_path}")
        
        # Load and parse JSON file
        with open(json_file_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        
        logger.info(f"Successfully loaded JSON file")
        
        # Convert JSON to readable text format
        if isinstance(json_data, dict):
            text_content = format_dict_to_text(json_data)
        elif isinstance(json_data, list):
            text_content = format_list_to_text(json_data)
        else:
            text_content = str(json_data)
        
        # Create filename that includes source name for identification
        base_filename = os.path.splitext(os.path.basename(json_file_path))[0]
        if source_name:
            temp_filename = f"{source_name}_{base_filename}.txt"
        else:
            temp_filename = f"{base_filename}.txt"
            source_name = base_filename
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as temp_file:
            # Add source identifier to the content itself
            content_with_source = f"SOURCE: {source_name}\n\n{text_content}"
            temp_file.write(content_with_source)
            temp_file_path = temp_file.name
        
        logger.info(f"Created temporary text file: {temp_file_path}")
        
        try:
            # Upload to Google Cloud Storage
            gcs_uri = upload_file_to_gcs(temp_file_path, project_id, bucket_name, temp_filename)
            logger.info(f"File uploaded to GCS: {gcs_uri}")
            
            # Check existing files in corpus to avoid duplicates
            existing_files_pager = rag.list_files(corpus_name=corpus_name)
            existing_files = list(existing_files_pager)
            
            file_exists = any(temp_filename in str(file.gcs_source) if hasattr(file, 'gcs_source') and file.gcs_source else False 
                            for file in existing_files)
            
            if file_exists:
                print(f"⚠️  File '{temp_filename}' already exists in corpus, skipping import")
                logger.info(f"File {temp_filename} already exists in corpus")
                return gcs_uri
            
            print(f"🚀 Importing JSON file '{temp_filename}' to RAG corpus from GCS...")
            logger.info(f"Importing file from GCS to RAG corpus: {gcs_uri}")
            
            # Import the GCS file to RAG corpus
            # Note: We embed the source information in the filename and content instead of metadata
            rag.import_files(
                corpus_name,
                [gcs_uri],  # GCS URI instead of local path
                transformation_config=rag.TransformationConfig(
                    chunking_config=rag.ChunkingConfig(
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    ),
                ),
                max_embedding_requests_per_min=1000,
            )
            
            logger.info("JSON file imported successfully to RAG corpus")
            print(f"✅ JSON file '{temp_filename}' imported successfully with source identifier: {source_name}!")
            
            return gcs_uri
            
        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_file_path)
                logger.info(f"Cleaned up temporary file: {temp_file_path}")
            except Exception as e:
                logger.warning(f"Failed to clean up temporary file: {e}")

    except Exception as e:
        logger.error(f"Failed to process JSON file: {str(e)}")
        print(f"Error processing JSON file: {str(e)}")
        raise

def upload_file_to_gcs(file_path: str, project_id: str, bucket_name: str, blob_name: str) -> str:
    """
    Upload a file to Google Cloud Storage.
    
    Args:
        file_path: Path to local file
        project_id: Google Cloud project ID
        bucket_name: GCS bucket name
        blob_name: Name for the blob in GCS
    
    Returns:
        GCS URI of uploaded file
    """
    try:
        logger.info(f"Uploading file to GCS bucket: {bucket_name}")
        
        # Initialize GCS client
        client = storage.Client(project=project_id)
        
        # Get or create bucket
        try:
            bucket = client.bucket(bucket_name)
            bucket.reload()  # Check if bucket exists
        except Exception:
            logger.info(f"Creating new bucket: {bucket_name}")
            bucket = client.create_bucket(bucket_name, location="europe-west4")
            print(f"📦 Created new GCS bucket: {bucket_name}")
        
        # Upload file
        blob = bucket.blob(blob_name)
        blob.upload_from_filename(file_path)
        
        gcs_uri = f"gs://{bucket_name}/{blob_name}"
        logger.info(f"File uploaded successfully: {gcs_uri}")
        print(f"📤 Uploaded to GCS: {gcs_uri}")
        
        return gcs_uri
        
    except Exception as e:
        logger.error(f"Failed to upload file to GCS: {str(e)}")
        print(f"Error uploading to GCS: {str(e)}")
        raise

def format_dict_to_text(data: dict, indent: int = 0) -> str:
    """
    Convert dictionary to readable text format for RAG processing.
    
    Args:
        data: Dictionary to format
        indent: Current indentation level
    
    Returns:
        Formatted text string
    """
    text_parts = []
    indent_str = "  " * indent
    
    for key, value in data.items():
        if isinstance(value, dict):
            text_parts.append(f"{indent_str}{key}:")
            text_parts.append(format_dict_to_text(value, indent + 1))
        elif isinstance(value, list):
            text_parts.append(f"{indent_str}{key}:")
            text_parts.append(format_list_to_text(value, indent + 1))
        else:
            text_parts.append(f"{indent_str}{key}: {value}")
    
    return "\n".join(text_parts)

def format_list_to_text(data: list, indent: int = 0) -> str:
    """
    Convert list to readable text format for RAG processing.
    
    Args:
        data: List to format
        indent: Current indentation level
    
    Returns:
        Formatted text string
    """
    text_parts = []
    indent_str = "  " * indent
    
    for i, item in enumerate(data):
        if isinstance(item, dict):
            text_parts.append(f"{indent_str}Item {i + 1}:")
            text_parts.append(format_dict_to_text(item, indent + 1))
        elif isinstance(item, list):
            text_parts.append(f"{indent_str}Item {i + 1}:")
            text_parts.append(format_list_to_text(item, indent + 1))
        else:
            text_parts.append(f"{indent_str}Item {i + 1}: {item}")
    
    return "\n".join(text_parts)

def query_with_metadata_filter(
    rag_corpus,
    rag_model,
    query_text: str,
    source_filter: Optional[str] = None,
    top_k: int = 3,
    distance_threshold: float = 0.5
):
    """
    Query the RAG system with optional source filtering using file IDs.
    
    Args:
        rag_corpus: RAG corpus object
        rag_model: RAG model object (not used, created internally)
        query_text: Query string
        source_filter: Optional source name to filter by
        top_k: Number of top results to retrieve
        distance_threshold: Distance threshold for similarity
    
    Returns:
        RAG response and direct response
    """
    try:
        # Get file IDs for source filtering if specified
        file_ids = None
        if source_filter:
            file_ids = get_files_by_source(rag_corpus.name, source_filter)
            if not file_ids:
                print(f"⚠️ No files found matching source: {source_filter}")
                print("Available files in corpus:")
                existing_files_pager = rag.list_files(corpus_name=rag_corpus.name)
                existing_files = list(existing_files_pager)
                for i, file in enumerate(existing_files, 1):
                    print(f"  {i}. {file.display_name}")
            else:
                print(f"🔍 Filtering results by SOURCE: {source_filter} ({len(file_ids)} files)")
        else:
            print("🔍 No source filter applied - searching across all sources")
        
        # Create retrieval configuration
        rag_retrieval_config = create_rag_retrieval_config(
            top_k=top_k,
            distance_threshold=distance_threshold,
            metadata_filter={"SOURCE": source_filter} if source_filter else None
        )
        
        # Perform direct retrieval first to see what we get
        print(f"\n📊 Direct retrieval results:")
        direct_response = perform_direct_retrieval(rag_corpus, query_text, rag_retrieval_config, file_ids)
        
        # Show retrieval results
        if hasattr(direct_response, 'contexts') and direct_response.contexts:
            for i, context in enumerate(direct_response.contexts.contexts, 1):
                print(f"  Result {i}:")
                print(f"    📄 Text preview: {context.text[:150]}...")
                if hasattr(context, 'source_metadata') and context.source_metadata:
                    print(f"    🏷️ Metadata: {context.source_metadata}")
                print()
        else:
            print("  No context results found")
        
        # Create RAG retrieval tool with the same configuration
        rag_retrieval_tool = create_rag_retrieval_tool(rag_corpus, rag_retrieval_config, file_ids)
        
        # Create new model instance with filtered tool
        filtered_rag_model = GenerativeModel(
            model_name="gemini-2.0-flash-lite", 
            tools=[rag_retrieval_tool]
        )
        
        # Generate enhanced response
        print(f"🤖 Generating enhanced response...")
        enhanced_response = generate_rag_content(filtered_rag_model, query_text)
        
        return enhanced_response, direct_response
        
    except Exception as e:
        logger.error(f"Failed to query with metadata filter: {str(e)}")
        print(f"Error querying with metadata filter: {str(e)}")
        raise

def query_rag_raw_results(
    rag_corpus,
    query_text: str,
    source_filter: Optional[str] = None,
    top_k: int = 5,
    distance_threshold: float = 0.5,
    show_full_text: bool = False
):
    """
    Query the RAG system and return raw documents with scores, without LLM processing.
    
    Args:
        rag_corpus: RAG corpus object
        query_text: Query string
        source_filter: Optional source name to filter by
        top_k: Number of top results to retrieve
        distance_threshold: Distance threshold for similarity
        show_full_text: If True, shows full text of documents, otherwise shows preview
    
    Returns:
        Dictionary containing raw results with metadata and scores
    """
    try:
        logger.info(f"Performing raw RAG search for query: '{query_text}'")
        
        # Get file IDs for source filtering if specified
        file_ids = None
        if source_filter:
            file_ids = get_files_by_source(rag_corpus.name, source_filter)
            if not file_ids:
                print(f"⚠️ No files found matching source: {source_filter}")
                return {
                    "query": query_text,
                    "source_filter": source_filter,
                    "results": [],
                    "total_results": 0,
                    "message": f"No files found for source: {source_filter}"
                }
            else:
                print(f"🔍 RAW SEARCH - Filtering by SOURCE: {source_filter} ({len(file_ids)} files)")
        else:
            print("🔍 RAW SEARCH - No source filter applied, searching across all sources")
        
        # Create retrieval configuration
        rag_retrieval_config = create_rag_retrieval_config(
            top_k=top_k,
            distance_threshold=distance_threshold
        )
        
        # Perform direct retrieval
        direct_response = perform_direct_retrieval(rag_corpus, query_text, rag_retrieval_config, file_ids)
        
        # Process and format results
        raw_results = []
        if hasattr(direct_response, 'contexts') and direct_response.contexts:
            print(f"📊 Found {len(direct_response.contexts.contexts)} raw results:")
            print("="*80)
            
            for i, context in enumerate(direct_response.contexts.contexts, 1):
                # Extract text content
                text_content = context.text if hasattr(context, 'text') else "No text available"
                text_preview = text_content[:200] + "..." if len(text_content) > 200 and not show_full_text else text_content
                
                # Extract metadata
                metadata = {}
                source_info = "Unknown"
                
                if hasattr(context, 'source_metadata') and context.source_metadata:
                    for key, value in context.source_metadata.items():
                        metadata[key] = value
                
                # Try to extract source from metadata or text content
                if "SOURCE:" in text_content[:100]:
                    try:
                        source_line = text_content.split('\n')[0]
                        if "SOURCE:" in source_line:
                            source_info = source_line.replace("SOURCE:", "").strip()
                    except:
                        pass
                
                # Extract similarity score (if available)
                similarity_score = None
                if hasattr(context, 'distance') and context.distance is not None:
                    similarity_score = 1.0 - context.distance  # Convert distance to similarity
                elif hasattr(context, 'score') and context.score is not None:
                    similarity_score = context.score
                
                # Create result object
                result = {
                    "rank": i,
                    "text": text_content if show_full_text else text_preview,
                    "full_text": text_content,
                    "text_length": len(text_content),
                    "source": source_info,
                    "metadata": metadata,
                    "similarity_score": similarity_score,
                    "distance": getattr(context, 'distance', None)
                }
                
                raw_results.append(result)
                
                # Print result summary
                print(f"📄 Result #{i}:")
                print(f"   📝 Text ({len(text_content)} chars): {text_preview}")
                print(f"   🏷️  Source: {source_info}")
                if similarity_score is not None:
                    print(f"   📊 Similarity Score: {similarity_score:.4f}")
                if hasattr(context, 'distance') and context.distance is not None:
                    print(f"   📏 Distance: {context.distance:.4f}")
                if metadata:
                    print(f"   🏷️  Metadata: {metadata}")
                print("-" * 40)
        
        else:
            print("❌ No results found for the query")
            
        # Prepare final response
        response_data = {
            "query": query_text,
            "source_filter": source_filter,
            "results": raw_results,
            "total_results": len(raw_results),
            "top_k": top_k,
            "distance_threshold": distance_threshold,
            "file_ids_used": file_ids
        }
        
        # Summary
        print(f"\n📈 RAW SEARCH SUMMARY:")
        print(f"   🔍 Query: '{query_text}'")
        print(f"   🏷️  Source Filter: {source_filter or 'None'}")
        print(f"   📊 Results Found: {len(raw_results)}")
        print(f"   🎯 Top K: {top_k}")
        print(f"   📏 Distance Threshold: {distance_threshold}")
        
        logger.info(f"Raw RAG search completed. Found {len(raw_results)} results.")
        return response_data
        
    except Exception as e:
        logger.error(f"Failed to perform raw RAG search: {str(e)}")
        print(f"Error in raw RAG search: {str(e)}")
        raise


def main():
    """Main function to orchestrate the RAG workflow with metadata filtering."""
    # Configuration
    REGION = "europe-west4"
    PROJECT_ID = "gapmaanim"
    display_name = "test_corpus"    
    
    # הגדרות לקובץ המקומי ו-GCS
    local_json_path = "files/data.json"  # הקובץ המקומי שלך
    gcs_bucket_name = f"{PROJECT_ID}-rag-data"  # שם ה-bucket ב-GCS
    source_name = "budget_data_2024"  # שם מותאם אישית למטהדאטה
    
    model_name = "gemini-2.0-flash-lite"
    query_text = "אלו מענים משויכים לתקציב תשתיות בית ספריות"
    
    # Initialize Vertex AI
    initialize_vertex_ai(PROJECT_ID, REGION)
    
    # Create embedding model configuration
    embedding_model_config = create_embedding_model_config()
    
    # Get or create RAG corpus
    rag_corpus = get_or_create_rag_corpus(display_name, embedding_model_config)  
   
    # Upload JSON file to GCS and import to corpus with metadata
    gcs_uri = upload_json_to_gcs_and_import_to_rag(
        rag_corpus.name, 
        local_json_path, 
        PROJECT_ID,
        gcs_bucket_name,
        source_name=source_name  # Add custom source name
    )
    print(f"📁 File available at: {gcs_uri}")
    
    # 111
    query_rag_raw_results(rag_corpus,query_text)

    # 1111
    
    
    
    
    # # Example 1: Query without filtering (searches all sources)
    # print(f"\n" + "="*80)
    # print(f"🔍 QUERYING WITHOUT SOURCE FILTER")
    # print(f"="*80)
    
    # enhanced_response, direct_response = query_with_metadata_filter(
    #     rag_corpus=rag_corpus,
    #     rag_model=None,  # Will be created inside the function
    #     query_text=query_text,
    #     source_filter=None  # No filtering
    # )
    
    # print("📝 Enhanced RAG response (all sources):")
    # print(enhanced_response.text)
    
    # # Example 2: Query with source filtering
    # print(f"\n" + "="*80)
    # print(f"🔍 QUERYING WITH SOURCE FILTER: {source_name}")
    # print(f"="*80)
    
    # enhanced_response_filtered, direct_response_filtered = query_with_metadata_filter(
    #     rag_corpus=rag_corpus,
    #     rag_model=None,  # Will be created inside the function
    #     query_text=query_text,
    #     source_filter=source_name  # Filter by specific source
    # )
    
    # print(f"📝 Enhanced RAG response (filtered by {source_name}):")
    # print(enhanced_response_filtered.text)
    
    # # Example 3: Query with non-existent source (should return no results)
    # print(f"\n" + "="*80)
    # print(f"🔍 QUERYING WITH NON-EXISTENT SOURCE FILTER")
    # print(f"="*80)
    
    # try:
    #     enhanced_response_empty, direct_response_empty = query_with_metadata_filter(
    #         rag_corpus=rag_corpus,
    #         rag_model=None,
    #         query_text=query_text,
    #         source_filter="non_existent_source"
    #     )
        
    #     print("📝 Enhanced RAG response (non-existent source):")
    #     print(enhanced_response_empty.text)
    # except Exception as e:
    #     print(f"⚠️ No results found for non-existent source: {e}")

if __name__ == "__main__":
    main()