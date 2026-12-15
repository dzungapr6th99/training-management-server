/** Câu của agent / câu chào dùng `**đậm**` và `` `mã` ``: hiện thành chữ đậm và mã thay vì ký tự thô. Chỉ hai dấu
 *  này, không phải trình dựng markdown đầy đủ; nội dung vẫn là text React (không chèn HTML). Dùng chung cho mọi khung
 *  chat của Copilot. */
export function InlineMarks({ text }: { text: string }) {
  const parts = text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/g);
  return (
    <>
      {parts.map((p, i) =>
        p.startsWith("**") && p.endsWith("**") && p.length > 4 ? (
          <strong key={i}>{p.slice(2, -2)}</strong>
        ) : p.startsWith("`") && p.endsWith("`") && p.length > 2 ? (
          <code key={i} className="rounded bg-muted px-1 font-mono text-[0.85em]">
            {p.slice(1, -1)}
          </code>
        ) : (
          p
        ),
      )}
    </>
  );
}
