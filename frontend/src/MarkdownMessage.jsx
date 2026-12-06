import React from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';

const INLINE_TOKEN_RE = /(\*\*[^*\n]+?\*\*|\*[^*\n]+?\*|`[^`\n]+?`|\$[^$\n]+?\$)/g;

function renderMathHtml(expr, displayMode) {
  try {
    return katex.renderToString(expr.trim(), {
      displayMode,
      throwOnError: false,
      strict: false,
    });
  } catch {
    return null;
  }
}

function renderInline(text, keyPrefix = 'in') {
  if (!text) return null;
  const parts = String(text).split(INLINE_TOKEN_RE);
  return parts.map((part, idx) => {
    if (!part) return null;
    const key = `${keyPrefix}-${idx}`;
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return <strong key={key}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith('*') && part.endsWith('*') && part.length > 2) {
      return <em key={key}>{part.slice(1, -1)}</em>;
    }
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code key={key} className="md-inline-code">
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith('$') && part.endsWith('$') && part.length > 2) {
      const html = renderMathHtml(part.slice(1, -1), false);
      if (html) {
        return <span key={key} className="md-math-inline" dangerouslySetInnerHTML={{ __html: html }} />;
      }
    }
    return <React.Fragment key={key}>{part}</React.Fragment>;
  });
}

export default function MarkdownMessage({ content }) {
  const raw = String(content || '');
  if (!raw.trim()) return null;

  const lines = raw.split(/\r?\n/);
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const trimmed = lines[i].trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // Fenced code block
    if (trimmed.startsWith('```')) {
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push(
        <pre key={`code-${blocks.length}`} className="md-pre">
          <code>{codeLines.join('\n')}</code>
        </pre>
      );
      continue;
    }

    // Display math block $$...$$
    if (trimmed.startsWith('$$')) {
      let expr = '';
      if (trimmed.endsWith('$$') && trimmed.length > 4) {
        expr = trimmed.slice(2, -2);
        i += 1;
      } else {
        const mathLines = [trimmed.slice(2)];
        i += 1;
        while (i < lines.length && !lines[i].includes('$$')) {
          mathLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) {
          mathLines.push(lines[i].replace(/\$\$/g, ''));
          i += 1;
        }
        expr = mathLines.join('\n');
      }
      const html = renderMathHtml(expr, true);
      blocks.push(
        html ? (
          <div
            key={`math-${blocks.length}`}
            className="md-math-block"
            dangerouslySetInnerHTML={{ __html: html }}
          />
        ) : (
          <pre key={`math-${blocks.length}`} className="md-pre">
            {expr}
          </pre>
        )
      );
      continue;
    }

    // Horizontal divider
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      blocks.push(<hr key={`hr-${blocks.length}`} className="md-hr" />);
      i += 1;
      continue;
    }

    // Headings (# .. ####)
    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const text = headingMatch[2];
      const Tag = `h${Math.min(4, level)}`;
      blocks.push(
        <Tag key={`h-${blocks.length}`} className={`md-h${level}`}>
          {renderInline(text, `h-${blocks.length}`)}
        </Tag>
      );
      i += 1;
      continue;
    }

    // Unordered list (- or *)
    if (/^[-*]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*]\s+/, ''));
        i += 1;
      }
      blocks.push(
        <ul key={`ul-${blocks.length}`} className="md-list">
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item, `ul-${blocks.length}-${idx}`)}</li>
          ))}
        </ul>
      );
      continue;
    }

    // Ordered list (1. ...)
    if (/^\d+[\.\)]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+[\.\)]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+[\.\)]\s+/, ''));
        i += 1;
      }
      blocks.push(
        <ol key={`ol-${blocks.length}`} className="md-list">
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item, `ol-${blocks.length}-${idx}`)}</li>
          ))}
        </ol>
      );
      continue;
    }

    // Paragraph (collect consecutive plain lines)
    const paraLines = [];
    while (i < lines.length) {
      const cur = lines[i].trim();
      if (
        !cur ||
        cur.startsWith('```') ||
        cur.startsWith('$$') ||
        /^#{1,4}\s+/.test(cur) ||
        /^[-*]\s+/.test(cur) ||
        /^\d+[\.\)]\s+/.test(cur) ||
        /^(-{3,}|\*{3,}|_{3,})$/.test(cur)
      ) {
        break;
      }
      paraLines.push(lines[i].trim());
      i += 1;
    }
    blocks.push(
      <p key={`p-${blocks.length}`} className="md-p">
        {renderInline(paraLines.join('\n'), `p-${blocks.length}`)}
      </p>
    );
  }

  return <div className="md-body">{blocks}</div>;
}
