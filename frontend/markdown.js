/**
 * markdown.js — Safe, single-pass Markdown-to-HTML converter for Hive.
 *
 * - Single-pass lexer protects strings, HTML entities, and comments before keyword/number spans.
 * - Blocks dangerous link protocols (javascript:, data:, vbscript:).
 * - Supports balanced single-level parens in URLs.
 * - Safari-safe italic matching without lookbehind.
 * - Handles markdown tables with or without trailing pipes and single header rows.
 * - No inline onclick strings — copy buttons are handled via delegated listeners.
 */

export const MarkdownRenderer = (() => {
    function escapeHtml(text) {
        if (!text) return '';
        const map = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' };
        return String(text).replace(/[&<>"']/g, (c) => map[c]);
    }

    function sanitizeUrl(rawUrl) {
        const trimmed = (rawUrl || '').trim();
        if (!trimmed) return '#';
        if (trimmed.startsWith('#') || trimmed.startsWith('/')) return trimmed;
        try {
            const parsed = new URL(trimmed, 'https://localhost');
            if (['http:', 'https:', 'mailto:'].includes(parsed.protocol)) {
                return trimmed;
            }
        } catch {
            return '#';
        }
        return '#';
    }

    function renderInline(text) {
        let result = escapeHtml(text);

        // Protect inline code spans first so bold/italic/links don't mutate code
        const inlineCodes = [];
        result = result.replace(/`([^`]+?)`/g, (_, code) => {
            const idx = inlineCodes.length;
            inlineCodes.push(`<code class="md-inline-code">${code}</code>`);
            return `\x00ICODE${idx}\x00`;
        });

        // Links [label](url) allowing one level of balanced parentheses in URLs
        result = result.replace(
            /\[([^\]]+)\]\(((?:[^()\s]+|\([^()\s]*\))+)\)/g,
            (_, label, url) => {
                const decoded = url
                    .replace(/&amp;/g, '&')
                    .replace(/&quot;/g, '"')
                    .replace(/&#039;/g, "'")
                    .replace(/&lt;/g, '<')
                    .replace(/&gt;/g, '>');
                const safe = escapeHtml(sanitizeUrl(decoded));
                return `<a href="${safe}" target="_blank" rel="noopener noreferrer">${label}</a>`;
            }
        );

        // Bold + Italic
        result = result.replace(/\*\*\*(\S(?:.*?\S)?)\*\*\*/g, '<strong><em>$1</em></strong>');
        // Bold
        result = result.replace(/\*\*(\S(?:.*?\S)?)\*\*/g, '<strong>$1</strong>');
        // Safari-safe italic (no lookbehind)
        result = result.replace(/\*(\S(?:[^*]*?\S)?)\*/g, '<em>$1</em>');
        // Strikethrough
        result = result.replace(/~~(\S(?:.*?\S)?)~~/g, '<del>$1</del>');

        // Restore inline code placeholders
        result = result.replace(/\x00ICODE(\d+)\x00/g, (_, idx) => inlineCodes[Number(idx)]);
        return result;
    }

    function highlightCode(code, lang) {
        let escaped = escapeHtml(code);
        const normalizedLang = (lang || '').toLowerCase().trim();

        const keywords = {
            python: /\b(def|class|import|from|return|if|elif|else|for|while|try|except|finally|with|as|yield|lambda|pass|break|continue|and|or|not|in|is|None|True|False|self|async|await|raise|print)\b/g,
            javascript: /\b(const|let|var|function|return|if|else|for|while|do|switch|case|break|continue|class|extends|new|this|super|import|export|default|from|try|catch|finally|throw|async|await|typeof|instanceof|null|undefined|true|false|console|document|window)\b/g,
            js: /\b(const|let|var|function|return|if|else|for|while|do|switch|case|break|continue|class|extends|new|this|super|import|export|default|from|try|catch|finally|throw|async|await|typeof|instanceof|null|undefined|true|false|console|document|window)\b/g,
            typescript: /\b(const|let|var|function|return|if|else|for|while|do|switch|case|break|continue|class|extends|new|this|super|import|export|default|from|try|catch|finally|throw|async|await|typeof|instanceof|null|undefined|true|false|interface|type|enum|implements|public|private|protected|readonly|abstract)\b/g,
            ts: /\b(const|let|var|function|return|if|else|for|while|do|switch|case|break|continue|class|extends|new|this|super|import|export|default|from|try|catch|finally|throw|async|await|typeof|instanceof|null|undefined|true|false|interface|type|enum|implements|public|private|protected|readonly|abstract)\b/g,
            html: /(&lt;\/?)([\w-]+)/g,
            css: /\b(color|background|margin|padding|border|font|display|position|width|height|flex|grid|transition|animation|transform|opacity|z-index|overflow|cursor|text-align)\b/g,
            bash: /\b(sudo|apt|pip|npm|cd|ls|mkdir|rm|cp|mv|echo|cat|grep|chmod|chown|curl|wget|git|docker|python|node|uvicorn)\b/g,
            shell: /\b(sudo|apt|pip|npm|cd|ls|mkdir|rm|cp|mv|echo|cat|grep|chmod|chown|curl|wget|git|docker|python|node|uvicorn)\b/g,
            sh: /\b(sudo|apt|pip|npm|cd|ls|mkdir|rm|cp|mv|echo|cat|grep|chmod|chown|curl|wget|git|docker|python|node|uvicorn)\b/g,
            rust: /\b(fn|let|mut|pub|struct|enum|impl|trait|use|mod|match|if|else|for|while|loop|return|Some|None|Ok|Err|async|await)\b/g,
            go: /\b(func|var|const|type|struct|interface|package|import|return|if|else|for|range|switch|case|defer|go|chan|select|nil|true|false)\b/g,
            sql: /\b(SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|INDEX|JOIN|LEFT|ON|ORDER|BY|GROUP|LIMIT|AS|AND|OR|NOT|NULL)\b/gi,
        };

        // Step 1: Extract strings, HTML entities, & comments into placeholders (zero HTML emitted yet)
        const tokens = [];
        const stash = (cls, text) => {
            const idx = tokens.length;
            tokens.push(`<span class="${cls}">${text}</span>`);
            return `\x00TOK${idx}\x00`;
        };
        const stashRaw = (text) => {
            const idx = tokens.length;
            tokens.push(text);
            return `\x00TOK${idx}\x00`;
        };

        const hashCommentLangs = new Set([
            '', 'python', 'py', 'bash', 'sh', 'shell', 'zsh', 'yaml', 'yml', 'toml', 'ruby', 'rb', 'perl', 'r',
        ]);
        const strCommentRe = hashCommentLangs.has(normalizedLang)
            ? /(?:(&quot;(?:\\.|(?!&quot;).)*&quot;|&#039;(?:\\.|(?!&#039;).)*&#039;)|(&#?\w+;)|(\/\/[^\n]*|#[^\n]*))/g
            : /(?:(&quot;(?:\\.|(?!&quot;).)*&quot;|&#039;(?:\\.|(?!&#039;).)*&#039;)|(&#?\w+;)|(\/\/[^\n]*))/g;

        escaped = escaped.replace(strCommentRe, (match, strTok, entityTok, commentTok) => {
            if (strTok) return stash('hl-string', strTok);
            if (entityTok) return stashRaw(entityTok);
            return stash('hl-comment', commentTok);
        });

        // Step 2: Language keywords into placeholders (so `class=` HTML attrs aren't emitted until Step 4)
        if (keywords[normalizedLang]) {
            if (normalizedLang === 'html') {
                escaped = escaped.replace(keywords.html, (_, open, tag) => `${open}${stash('hl-keyword', tag)}`);
            } else {
                escaped = escaped.replace(keywords[normalizedLang], (m) => stash('hl-keyword', m));
            }
        }

        // Step 3: Numbers into placeholders (avoid matching digits inside \x00TOK123\x00!)
        escaped = escaped.replace(/\x00TOK\d+\x00|\b(\d+(?:\.\d+)?)\b/g, (m, num) =>
            num !== undefined ? stash('hl-number', num) : m
        );

        // Step 4: Expand all placeholders in one pass
        escaped = escaped.replace(/\x00TOK(\d+)\x00/g, (_, idx) => tokens[Number(idx)]);
        return escaped;
    }

    function parseTable(lines) {
        const rows = lines.filter((l) => l.trim() && !l.trim().match(/^\|?[\s\-:|]+\|?$/));
        if (rows.length === 0) return '';

        let html = '<div class="md-table-wrapper"><table class="md-table">';
        const hasBody = rows.length > 1;

        rows.forEach((row, i) => {
            const cells = row.split('|').map((c) => c.trim());
            if (cells.length > 0 && cells[0] === '') cells.shift();
            if (cells.length > 0 && cells[cells.length - 1] === '') cells.pop();

            const tag = i === 0 ? 'th' : 'td';
            if (i === 0) html += '<thead>';
            if (i === 1) html += '<tbody>';

            html += '<tr>';
            cells.forEach((cell) => {
                html += `<${tag}>${renderInline(cell)}</${tag}>`;
            });
            html += '</tr>';

            if (i === 0) html += '</thead>';
        });

        if (hasBody) html += '</tbody>';
        html += '</table></div>';
        return html;
    }

    function render(markdown) {
        if (!markdown) return '';

        const lines = markdown.replace(/\r\n?/g, '\n').split('\n');
        const htmlParts = [];
        let i = 0;

        while (i < lines.length) {
            const line = lines[i];
            const trimmed = line.trim();

            // Code blocks (``` or ~~~)
            if (trimmed.startsWith('```') || trimmed.startsWith('~~~')) {
                const fence = trimmed.slice(0, 3);
                const lang = trimmed.slice(3).trim();
                const codeLines = [];
                i++;
                while (i < lines.length && !lines[i].trim().startsWith(fence)) {
                    codeLines.push(lines[i]);
                    i++;
                }
                if (i < lines.length) i++;
                const code = codeLines.join('\n');
                const highlighted = highlightCode(code, lang);
                htmlParts.push(
                    `<div class="md-code-block">` +
                    `<div class="md-code-header">` +
                    `<span class="md-code-lang">${escapeHtml(lang || 'text')}</span>` +
                    `<button type="button" class="md-copy-btn">Copy</button>` +
                    `</div>` +
                    `<pre><code>${highlighted}</code></pre></div>`
                );
                continue;
            }

            // Tables
            if (trimmed.startsWith('|')) {
                const tableLines = [];
                while (i < lines.length && lines[i].trim().startsWith('|')) {
                    tableLines.push(lines[i]);
                    i++;
                }
                htmlParts.push(parseTable(tableLines));
                continue;
            }

            // Headings
            const headingMatch = trimmed.match(/^(#{1,6})\s+(.+)$/);
            if (headingMatch) {
                const level = headingMatch[1].length;
                htmlParts.push(`<h${level} class="md-heading">${renderInline(headingMatch[2])}</h${level}>`);
                i++;
                continue;
            }

            // Horizontal rule
            if (trimmed.match(/^(-{3,}|\*{3,}|_{3,})$/)) {
                htmlParts.push('<hr class="md-hr">');
                i++;
                continue;
            }

            // Blockquote
            if (trimmed.startsWith('>')) {
                const quoteLines = [];
                while (i < lines.length && lines[i].trim().startsWith('>')) {
                    quoteLines.push(lines[i].trim().replace(/^>\s?/, ''));
                    i++;
                }
                htmlParts.push(`<blockquote class="md-blockquote">${renderInline(quoteLines.join(' '))}</blockquote>`);
                continue;
            }

            // Unordered list
            if (trimmed.match(/^[-*+]\s+/)) {
                const listItems = [];
                while (i < lines.length && lines[i].trim().match(/^[-*+]\s+/)) {
                    listItems.push(lines[i].trim().replace(/^[-*+]\s+/, ''));
                    i++;
                }
                htmlParts.push(`<ul class="md-list">${listItems.map((item) => `<li>${renderInline(item)}</li>`).join('')}</ul>`);
                continue;
            }

            // Ordered list
            if (trimmed.match(/^\d+\.\s+/)) {
                const listItems = [];
                while (i < lines.length && lines[i].trim().match(/^\d+\.\s+/)) {
                    listItems.push(lines[i].trim().replace(/^\d+\.\s+/, ''));
                    i++;
                }
                htmlParts.push(`<ol class="md-list">${listItems.map((item) => `<li>${renderInline(item)}</li>`).join('')}</ol>`);
                continue;
            }

            if (trimmed === '') {
                i++;
                continue;
            }

            // Paragraph
            const paraLines = [];
            while (
                i < lines.length &&
                lines[i].trim() !== '' &&
                !lines[i].trim().match(/^#{1,6}\s+.+$/) &&
                !lines[i].trim().startsWith('```') &&
                !lines[i].trim().startsWith('~~~') &&
                !lines[i].trim().startsWith('|') &&
                !lines[i].trim().startsWith('>') &&
                !lines[i].trim().match(/^(-{3,}|\*{3,}|_{3,})$/) &&
                !lines[i].trim().match(/^[-*+]\s+/) &&
                !lines[i].trim().match(/^\d+\.\s+/)
            ) {
                paraLines.push(lines[i].trim());
                i++;
            }
            if (paraLines.length === 0) {
                paraLines.push(trimmed);
                i++;
            }
            htmlParts.push(`<p class="md-paragraph">${renderInline(paraLines.join(' '))}</p>`);
        }

        return htmlParts.join('\n');
    }

    return { render, escapeHtml, renderInline, sanitizeUrl };
})();

export default MarkdownRenderer;
