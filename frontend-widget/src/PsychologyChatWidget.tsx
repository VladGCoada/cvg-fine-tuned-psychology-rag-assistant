import React, { useState } from "react";
import { askPsychologyRag, ChatResponse } from "./api";
import "./styles.css";

type Props = {
  apiBaseUrl?: string;
  defaultModality?: string;
};

export function PsychologyChatWidget({ apiBaseUrl = "http://localhost:8000", defaultModality = "" }: Props) {
  const [query, setQuery] = useState("");
  const [modality, setModality] = useState(defaultModality);
  const [result, setResult] = useState<ChatResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!query.trim()) {
      return;
    }
    setLoading(true);
    setError("");
    try {
      setResult(await askPsychologyRag(apiBaseUrl, query, modality));
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="psych-rag-widget">
      <form onSubmit={submit} className="psych-rag-form">
        <textarea value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Ask a psychotherapy question" />
        <div className="psych-rag-controls">
          <input value={modality} onChange={(event) => setModality(event.target.value)} placeholder="modality" />
          <button type="submit" disabled={loading || !query.trim()}>
            {loading ? "Asking" : "Ask"}
          </button>
        </div>
      </form>
      {error && <div className="psych-rag-error">{error}</div>}
      {result && (
        <article className="psych-rag-answer">
          <p className="psych-rag-notice">{result.safety_notice}</p>
          <div className="psych-rag-text">{result.answer}</div>
          <div className="psych-rag-citations">
            {result.citations.map((citation) => (
              <div key={citation.index}>
                [{citation.index}] {citation.label}
              </div>
            ))}
          </div>
        </article>
      )}
    </section>
  );
}
