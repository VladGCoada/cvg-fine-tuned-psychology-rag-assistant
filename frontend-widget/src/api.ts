export type Citation = {
  index: number;
  label: string;
  score: number;
  snippet?: string;
};

export type ChatResponse = {
  answer: string;
  citations: Citation[];
  route: string;
  qa_score: number;
  book_score: number;
  latency_ms: number;
  safety_notice: string;
};

export async function askPsychologyRag(
  baseUrl: string,
  query: string,
  modality?: string,
): Promise<ChatResponse> {
  const response = await fetch(`${baseUrl.replace(/\/$/, "")}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, modality: modality || null }),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail || `Chat request failed: ${response.status}`);
  }
  return response.json();
}
