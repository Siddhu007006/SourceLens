"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Fragment, type ReactNode } from "react";
import type { Citation, TransparencyPanel } from "@/lib/api";

type AnswerRendererProps = {
  answer: string;
  citations: Citation[];
  transparency?: TransparencyPanel | null;
  onCitationClick?: (citationIndex: number) => void;
};

export default function AnswerRenderer({ answer, citations, transparency, onCitationClick }: AnswerRendererProps) {
  // Build mapping from citation marker to array index
  // Extracts all source numbers in order of first appearance
  const buildCitationMarkerMap = (): Map<string, number> => {
    if (transparency) {
      const map = new Map<string, number>();
      for (const chunk of transparency.cited_chunks) {
        const index = citations.findIndex(c => c.chunk_id === chunk.chunk_id);
        if (index < 0) continue;
        for (const marker of chunk.citation_markers) {
          if (/^S\d+$/.test(marker)) map.set(marker.slice(1), index);
        }
      }
      return map;
    }
    const bracketPattern = /\[S\d+(?:\s*,\s*S\d+)*\]/g;
    const markers: string[] = [];
    const seenMarkers = new Set<string>();
    let match;

    while ((match = bracketPattern.exec(answer)) !== null) {
      // Extract all digits from this bracket
      const digits = match[0].match(/\d+/g) || [];
      for (const digit of digits) {
        if (!seenMarkers.has(digit)) {
          markers.push(digit);
          seenMarkers.add(digit);
        }
      }
    }

    const map = new Map<string, number>();
    if (markers.length !== citations.length) return map;
    markers.forEach((marker, index) => {
      map.set(marker, index);
    });

    return map;
  };

  const citationMarkerMap = buildCitationMarkerMap();

  // Process text to replace citation markers with React elements
  // Supports both [S1] and [S1, S3] patterns
  const processCitationsInText = (text: string): ReactNode[] => {
    const parts: ReactNode[] = [];
    const bracketPattern = /\[S\d+(?:\s*,\s*S\d+)*\]/g;
    let lastIndex = 0;
    let match;
    let key = 0;

    while ((match = bracketPattern.exec(text)) !== null) {
      // Add text before citation
      if (match.index > lastIndex) {
        parts.push(text.slice(lastIndex, match.index));
      }

      // Extract all source numbers from this bracket
      const sourceNumbers = match[0].match(/\d+/g) || [];

      if (sourceNumbers.length === 1) {
        // Single citation [S1]
        const markerNumber = sourceNumbers[0];
        const citationIndex = citationMarkerMap.get(markerNumber);

        if (citationIndex !== undefined && citationIndex < citations.length) {
          parts.push(
            <button
              key={`cite-${key++}`}
              className="citation-badge"
              onClick={() => onCitationClick?.(citationIndex)}
              title={`Jump to source: ${citations[citationIndex].filename}`}
              type="button"
            >
              [S{markerNumber}]
            </button>
          );
        } else {
          parts.push(match[0]);
        }
      } else if (sourceNumbers.length > 1) {
        // Grouped citation [S1, S3]
        const buttons: ReactNode[] = [];
        sourceNumbers.forEach((markerNumber, idx) => {
          const citationIndex = citationMarkerMap.get(markerNumber);
          if (citationIndex !== undefined && citationIndex < citations.length) {
            buttons.push(
              <button
                key={`cite-${key++}`}
                className="citation-badge"
                onClick={() => onCitationClick?.(citationIndex)}
                title={`Jump to source: ${citations[citationIndex].filename}`}
                type="button"
              >
                [S{markerNumber}]
              </button>
            );
          } else {
            buttons.push(<span key={`unknown-${key++}`}>[S{markerNumber}]</span>);
          }
          if (idx < sourceNumbers.length - 1) buttons.push(" ");
        });

        if (buttons.length > 0) {
          parts.push(<span key={`group-${key++}`}>{buttons}</span>);
        } else {
          parts.push(match[0]);
        }
      }

      lastIndex = match.index + match[0].length;
    }

    // Add remaining text
    if (lastIndex < text.length) {
      parts.push(text.slice(lastIndex));
    }

    return parts.length > 0 ? parts : [text];
  };

  // Process children recursively
  const processChildren = (children: ReactNode): ReactNode => {
    if (typeof children === "string") {
      return <>{processCitationsInText(children)}</>;
    }

    if (Array.isArray(children)) {
      return <>{children.map((child, idx) => (
        <Fragment key={idx}>{processChildren(child)}</Fragment>
      ))}</>;
    }

    return children;
  };

  return (
    <div className="markdown-content">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          html: () => null,
          p: ({ children }) => <p>{processChildren(children)}</p>,
          li: ({ children }) => <li>{processChildren(children)}</li>,
          strong: ({ children }) => <strong>{processChildren(children)}</strong>,
          em: ({ children }) => <em>{processChildren(children)}</em>,
          a: ({ children, href }) => <a href={href}>{children}</a>,
          h1: ({ children }) => <h1>{processChildren(children)}</h1>,
          h2: ({ children }) => <h2>{processChildren(children)}</h2>,
          h3: ({ children }) => <h3>{processChildren(children)}</h3>,
          td: ({ children }) => <td>{processChildren(children)}</td>,
          th: ({ children }) => <th>{processChildren(children)}</th>,
          table: ({ children }) => <div className="sl-table-scroll"><table>{children}</table></div>,
          code: ({ children }) => <code>{children}</code>,
          pre: ({ children }) => <pre>{children}</pre>,
        }}
      >
        {answer}
      </ReactMarkdown>
    </div>
  );
}