// parse and highlight what `gh pr diff` prints
import hljs from "highlight.js/lib/core";
import markdown from "highlight.js/lib/languages/markdown";
import python from "highlight.js/lib/languages/python";
import yaml from "highlight.js/lib/languages/yaml";

hljs.registerLanguage("py", python);
hljs.registerLanguage("md", markdown);
hljs.registerLanguage("yml", yaml);

export type Line = { kind: "add" | "del" | "same" | "hunk"; old: number; new: number; text: string };
export type File = { path: string; added: number; removed: number; lines: Line[] };

export function parse(diff: string): File[] {
  // every line of file content is indented by one character so this only matches headers
  return diff
    .split(/^diff --git /m)
    .slice(1)
    .map((section) => {
      const [header, ...rest] = section.split("\n");
      const file: File = { path: header.slice(header.lastIndexOf(" b/") + 3), added: 0, removed: 0, lines: [] };
      let [before, after] = [0, 0];
      const start = rest.findIndex((line) => line.startsWith("@@"));
      // a rename or a binary file has no hunks
      for (const line of start < 0 ? [] : rest.slice(start)) {
        const text = line.slice(1);
        if (line[0] === "@") {
          const [, old, fresh] = line.match(/^@@ -(\d+)\S* \+(\d+)/)!;
          [before, after] = [Number(old), Number(fresh)];
          file.lines.push({ kind: "hunk", old: 0, new: 0, text: line });
        } else if (line[0] === "+") {
          file.lines.push({ kind: "add", old: 0, new: after++, text });
          file.added++;
        } else if (line[0] === "-") {
          file.lines.push({ kind: "del", old: before++, new: 0, text });
          file.removed++;
        } else if (line[0] === " ") {
          file.lines.push({ kind: "same", old: before++, new: after++, text });
        }
      }
      return file;
    });
}

// escaped HTML for one line of code
export function highlight(path: string, text: string): string {
  const language = path.slice(path.lastIndexOf(".") + 1);
  if (hljs.getLanguage(language)) return hljs.highlight(text, { language }).value;
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;");
}
