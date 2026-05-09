CREATE INDEX IF NOT EXISTS idx_documents_title ON documents(title);
CREATE INDEX IF NOT EXISTS idx_documents_modality ON documents(modality);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_modality ON chunks(modality);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(content_hash);
CREATE INDEX IF NOT EXISTS idx_qa_document ON qa_pairs(document_id);
CREATE INDEX IF NOT EXISTS idx_qa_modality ON qa_pairs(modality);
CREATE INDEX IF NOT EXISTS idx_logs_hash ON retrieval_logs(query_hash);
