// every open pull request in one ranked list: read the diff, decide, then run the batch
import { render } from "preact";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { type File, highlight, parse } from "./diff.ts";

type Action = "merge" | "close" | "skip";
type Remark = { author: { login: string } | null; body: string };
type PR = {
  number: number;
  title: string;
  author: { login: string };
  url: string;
  body: string;
  additions: number;
  deletions: number;
  isDraft: boolean;
  headRefOid: string;
  comments: Remark[];
  reviews: Remark[];
  closingIssuesReferences: { number: number; url: string }[];
  diff: string;
};
// one entry of `triage.json`, see `Review` in `triage.py`
type Review = {
  number: number;
  duplicate_of: number;
  summary: string;
  review: string;
  action: Action;
  post: string;
  suggested: string;
  status: "" | "queued" | "running" | "done" | "failed" | "held";
  error: string;
  note: string;
  typing: string;
  asked: number;
  answered: number;
};
type State = { reviews: Review[]; running: boolean };
type Data = State & { branch: string; prs: Record<string, PR> };
type Edit = Partial<Pick<Review, "action" | "post" | "typing">>;
type Send = (path: string, body: unknown) => Promise<boolean>;

// files with more changed lines than this start collapsed
const LARGE = 300;
const STOPPED = "the server stopped, so nothing is being saved";

// edits which the server hasn't saved yet
const unsaved = new Map<number, Edit>();
// requests go one at a time so an older one can't replace a newer one
let sending: Promise<unknown> = Promise.resolve();
function inOrder<T>(request: () => Promise<T>): Promise<T> {
  const result = sending.then(request);
  sending = result;
  return result;
}

function DiffFile({ file }: { file: File }) {
  const [open, setOpen] = useState(file.added + file.removed <= LARGE);
  return (
    <section class="file">
      <button class="path" onClick={() => setOpen(!open)}>
        <span>{file.path}</span>
        <Size added={file.added} removed={file.removed} />
        <span class="muted">{open ? "hide" : "show"}</span>
      </button>
      {open && (
        <div class="code">
          <table>
            {file.lines.map((line) => (
              <tr class={line.kind}>
                <td class="line">{line.old || ""}</td>
                <td class="line">{line.new || ""}</td>
                <td dangerouslySetInnerHTML={{ __html: highlight(file.path, line.text) }} />
              </tr>
            ))}
          </table>
        </div>
      )}
    </section>
  );
}

// text with `code` set apart
function Inline({ text }: { text: string }) {
  return <>{text.split("`").map((part, index) => (index % 2 ? <code>{part}</code> : part))}</>;
}

// text with fenced code set apart
function Prose({ text }: { text: string }) {
  return (
    <div class="prose">
      {text
        .replace(/\r/g, "")
        .split("```")
        .map((part, index) => (index % 2 ? <pre>{part.replace(/^.*\n/, "").trimEnd()}</pre> : <p><Inline text={part.trim()} /></p>))}
    </div>
  );
}

function Size({ added, removed }: { added: number; removed: number }) {
  return (
    <span class="size">
      <span class="plus">+{added}</span> <span class="minus">-{removed}</span>
    </span>
  );
}

function Decide(props: { pr: PR; review: Review; send: Send; next: () => void }) {
  const { pr, send, next } = props;
  const { number } = pr;
  const [, redraw] = useState(0);
  const review = { ...props.review, ...unsaved.get(number) };
  const { action, post, typing } = review;
  // every change is saved as it is made
  const edit = async (change: Edit) => {
    const changed = { ...unsaved.get(number), ...change };
    unsaved.set(number, changed);
    redraw((n) => n + 1);
    if ((await send("/edit", { number, ...changed })) && unsaved.get(number) === changed) unsaved.delete(number);
  };
  const choose = (chosen: Action) => {
    if (chosen === action) return;
    // a suggested post was written to close, so don't merge with it
    const untouched = post === "" || post === review.suggested;
    edit({ action: chosen, post: untouched ? (chosen === "close" ? review.suggested : "") : post });
  };
  const approve = async () => {
    if (await send("/edit", { number, action, post, approve: true, head: pr.headRefOid })) next();
  };
  const ask = async () => {
    if (await send("/edit", { number, note: typing })) redraw((n) => n + 1);
  };
  if (review.status === "done" || review.status === "running") return null;
  const waiting = review.asked > review.answered;
  return (
    <>
      <section class="panel">
        <h3>Decision and public comment</h3>
        <div class="actions">
          {(["merge", "close", "skip"] as const).map((choice) => (
            <button class={choice} aria-pressed={choice === action} onClick={() => choose(choice)}>
              {choice}
            </button>
          ))}
        </div>
        <textarea
          aria-label="public comment"
          disabled={action === "skip"}
          placeholder={action === "skip" ? "skip leaves the PR open and posts nothing" : "empty posts nothing"}
          value={action === "skip" ? "" : post}
          onInput={(event) => edit({ post: event.currentTarget.value })}
        />
        {review.status === "queued" ? (
          <button onClick={() => send("/edit", { number, approve: false })}>undo approval</button>
        ) : (
          <button class="primary" onClick={approve}>
            approve {action}
          </button>
        )}
      </section>
      <section class="panel">
        <h3>Private note to the agent</h3>
        {review.note && (
          <p class="muted">
            you: {review.note} {waiting && <em>(waiting for the agent)</em>}
          </p>
        )}
        <textarea
          aria-label="note to the agent"
          placeholder="ask for a change or a closer look"
          value={typing}
          onInput={(event) => edit({ typing: event.currentTarget.value })}
        />
        <button disabled={!typing.trim()} onClick={ask}>
          send note
        </button>
      </section>
    </>
  );
}

function Detail(props: { pr: PR; review: Review; send: Send; next: () => void }) {
  const { pr } = props;
  const files = useMemo(() => parse(pr.diff), [pr]);
  const remarks = [...pr.comments, ...pr.reviews].filter((remark) => remark.body);
  return (
    <div class="detail">
      <h2>{pr.title}</h2>
      <p class="muted">
        {pr.author.login}
        {pr.isDraft && ", draft"}
        {pr.closingIssuesReferences.map((issue) => (
          <>
            , fixes{" "}
            <a href={issue.url} target="_blank" rel="noreferrer">
              #{issue.number}
            </a>
          </>
        ))}
        ,{" "}
        <a href={pr.url} target="_blank" rel="noreferrer">
          open on GitHub
        </a>
      </p>
      <div class="columns">
        <section class="panel wide">
          <h3>Agent review</h3>
          <Prose text={props.review.review || "not reviewed yet"} />
        </section>
        <Decide {...props} />
        <section class="panel">
          <h3>Description</h3>
          <Prose text={pr.body || "no description"} />
        </section>
        <section class="panel">
          <h3>Discussion</h3>
          {remarks.length === 0 && <p class="muted">no comments</p>}
          {remarks.map((remark) => (
            <div class="remark">
              <b>{remark.author?.login ?? "ghost"}</b>
              <Prose text={remark.body} />
            </div>
          ))}
        </section>
      </div>
      {files.map((file) => (
        <DiffFile file={file} />
      ))}
    </div>
  );
}

function Row(props: {
  pr: PR;
  duplicate: boolean;
  open: boolean;
  toggle: () => void;
  review: Review;
  send: Send;
  next: () => void;
}) {
  const { pr, review, open } = props;
  const row = useRef<HTMLElement>(null);
  // the PR which just closed above this one moved everything
  useLayoutEffect(() => {
    if (open) row.current!.scrollIntoView({ block: "start" });
  }, [open]);
  const waiting = review.asked > review.answered && review.status === "";
  const status = waiting ? "waiting" : review.status;
  return (
    <article ref={row} class={`${props.duplicate ? "duplicate" : ""} ${open ? "open" : ""} ${status}`}>
      <button class="row" onClick={props.toggle} aria-expanded={open}>
        <span class="number">#{pr.number}</span>
        <span class="note"><Inline text={review.summary || pr.title} /></span>
        <Size added={pr.additions} removed={pr.deletions} />
        <span class={`chip ${review.action}`}>
          {status && (status === "queued" ? "approved " : `${status} `)}
          {review.summary ? review.action : "unreviewed"}
        </span>
      </button>
      {review.error && <p class="error">{review.error}</p>}
      {open && <Detail {...props} />}
    </article>
  );
}

function Confirm({ data, send }: { data: Data; send: Send }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const queued = data.reviews.filter((r) => r.status === "queued" && r.action !== "skip");
  queued.sort((a, b) => Number(a.action !== "merge") - Number(b.action !== "merge"));
  const rows = queued.map((r) => [r.number, r.action, r.post] as const);
  const decided = data.reviews.filter((r) => r.status).length;
  const run = () => {
    // exactly what is on screen, the server refuses anything else
    send("/run", rows);
    dialog.current!.close();
  };
  return (
    <footer>
      <span class="muted">
        {decided} of {data.reviews.length} decided, merging into <code>{data.branch}</code>
      </span>
      <button class="primary" disabled={!rows.length || data.running} onClick={() => dialog.current!.showModal()}>
        {data.running ? "running" : `run ${rows.length}`}
      </button>
      <dialog ref={dialog}>
        <h2>
          Run these {rows.length} on GitHub, merging into <code>{data.branch}</code>
        </h2>
        <ol>
          {rows.map(([number, action, post]) => (
            <li>
              <span class={`chip ${action}`}>{action}</span> #{number} {data.prs[number]?.title}
              <p class={post ? "post" : "muted"}>{post || "posts nothing"}</p>
            </li>
          ))}
        </ol>
        <div class="actions">
          <button onClick={() => dialog.current!.close()}>cancel</button>
          <button class="primary" onClick={run}>
            run all {rows.length}
          </button>
        </div>
      </dialog>
    </footer>
  );
}

function App({ initial }: { initial: Data }) {
  const [data, setData] = useState(initial);
  const [open, setOpen] = useState(0);
  const [error, setError] = useState("");
  const merge = (state: State) => setData((old) => ({ ...old, ...state }));

  // the agent's answers and the progress of a run, both from this machine
  useEffect(() => {
    const poll = async () => {
      try {
        merge(await (await fetch("/state.json", { signal: AbortSignal.timeout(5000) })).json());
        setError((old) => (old === STOPPED ? "" : old));
      } catch {
        setError(STOPPED);
      }
      setTimeout(() => inOrder(poll), 2000);
    };
    setTimeout(() => inOrder(poll), 2000);
  }, []);

  const request: Send = async (path, body) => {
    try {
      const response = await fetch(path, { method: "POST", body: JSON.stringify(body) });
      const result = await response.json();
      if (response.ok) merge(result);
      setError(response.ok ? "" : result.error);
      return response.ok;
    } catch {
      setError(STOPPED);
      return false;
    }
  };
  const send: Send = (path, body) => inOrder(() => request(path, body));

  // already best first, with duplicates after the PR they repeat
  const reviews = data.reviews.filter((r) => r.number in data.prs);
  const groups = new Map<number, Review[]>();
  for (const r of reviews) {
    const best = r.duplicate_of || r.number;
    groups.set(best, [...(groups.get(best) ?? []), r]);
  }
  const next = (number: number) => {
    const later = reviews.slice(reviews.findIndex((r) => r.number === number) + 1);
    setOpen(later.find((r) => !r.status)?.number ?? 0);
  };
  return (
    <>
      <main>
        <header>
          <h1>Trimesh Merge Review Dashboard</h1>
          <p>
            Every open trimesh PR that isn't yours, ranked best first by an agent that read the diffs. Each review says if
            it also ran the code. Open one to read it, then approve a merge or close, or send the agent a note.
          </p>
          <p>
            Nothing reaches GitHub until you press run and confirm. Merges go into <code>{data.branch}</code>, not{" "}
            <code>main</code>.
          </p>
        </header>
        {[...groups.values()].map((group) => (
          <div class="group">
            {group.map((r, index) => (
              <Row
                key={r.number}
                pr={data.prs[r.number]}
                review={r}
                duplicate={index > 0}
                open={open === r.number}
                toggle={() => setOpen(open === r.number ? 0 : r.number)}
                send={send}
                next={() => next(r.number)}
              />
            ))}
          </div>
        ))}
      </main>
      {error && <p class="toast error">{error}</p>}
      <Confirm data={data} send={send} />
    </>
  );
}

const initial: Data = await (await fetch("/data.json")).json();
render(<App initial={initial} />, document.getElementById("root")!);
