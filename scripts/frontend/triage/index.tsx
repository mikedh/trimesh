// every open pull request in one ranked list: read the diff, and decide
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
  status: "" | "queued" | "running" | "done" | "failed" | "held";
  error: string;
  chat: { agent: boolean; text: string; sending?: boolean }[];
  typing: string;
  asked: number;
  answered: number;
};
type State = { reviews: Review[] };
type Data = State & { branch: string; prs: Record<string, PR> };
// a change to one review, see `Review.edit` in `triage.py`
type Edit = { number: number; action?: Action; post?: string; typing?: string; note?: string; approve?: boolean; head?: string };
type Send = (change: Edit) => void;

// files with more changed lines than this start collapsed
const LARGE = 300;
const STOPPED = "the server stopped, so nothing is being saved";

// changes the server hasn't saved yet, which the page already shows
const queue: Edit[] = [];
let changes = 0;
const isDraft = (change: Edit) => change.note === undefined && change.approve === undefined;

// show a change before it is saved, with the same rules as `Review.edit`
function preview(review: Review, { note, approve, head, ...change }: Edit): Review {
  const next = { ...review, ...change };
  if (note !== undefined) {
    next.chat = [...next.chat, { agent: false, text: note, sending: true }];
    next.typing = "";
  }
  if (approve) Object.assign(next, { status: "queued", error: "", post: next.post.trim() });
  else if (next.status === "queued" && (change.action ?? change.post ?? approve) !== undefined) next.status = "";
  return next;
}

function DiffFile({ file }: { file: File }) {
  const [open, setOpen] = useState(file.added + file.removed <= LARGE);
  // highlighting is slow, so don't repeat it whenever anything on the page changes
  const table = useMemo(
    () => (
      <table>
        {file.lines.map((line) => (
          <tr class={line.kind}>
            <td class="line">{line.old || ""}</td>
            <td class="line">{line.new || ""}</td>
            <td dangerouslySetInnerHTML={{ __html: highlight(file.path, line.text) }} />
          </tr>
        ))}
      </table>
    ),
    [file],
  );
  return (
    <section class="file">
      <button class="path" onClick={() => setOpen(!open)}>
        <span>{file.path}</span>
        <Size added={file.added} removed={file.removed} />
        <span class="muted">{open ? "hide" : "show"}</span>
      </button>
      {open && <div class="code">{table}</div>}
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

// a diff with the library first, scrolled to the library hunk which changes the most code
function Changes({ library, others }: { library: File[]; others: File[] }) {
  const box = useRef<HTMLDivElement>(null);
  const code = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    let best: { row?: Element; size: number } = { size: 0 };
    let hunk = { ...best };
    for (const row of code.current!.querySelectorAll("tr")) {
      if (row.className === "hunk") hunk = { size: 0 };
      // comments and blank lines aren't what a change is about
      const text = row.lastElementChild!.textContent!.trim();
      if (!["add", "del"].includes(row.className) || !text || text.startsWith("#")) continue;
      hunk = { row: hunk.row ?? row, size: hunk.size + 1 };
      if (hunk.size > best.size) best = hunk;
    }
    if (!best.row) return;
    // leave room above it for the file name and a few lines of context
    const offset = best.row.getBoundingClientRect().top - box.current!.getBoundingClientRect().top;
    box.current!.scrollTop = offset - 130;
  }, [library]);
  return (
    <div class="library" ref={box} tabIndex={0}>
      <div ref={code}>
        {library.map((file) => (
          <DiffFile file={file} />
        ))}
        {library.length === 0 && <p class="muted">doesn't change the library</p>}
      </div>
      {others.map((file) => (
        <DiffFile file={file} />
      ))}
    </div>
  );
}

// private notes to the agent with its replies under them
function Chat({ review, send }: { review: Review; send: Send }) {
  const { number } = review;
  const { typing } = review;
  const ask = () => typing.trim() && send({ number, note: typing });
  const finished = review.status === "done" || review.status === "running";
  return (
    <div class="chat">
      {review.chat.map(({ agent, text, sending }) => (
        <div class={agent ? "reply" : "mine"}>
          <b>{agent ? "agent" : "you"}</b> {sending && <span class="muted">sending...</span>}
          <Prose text={text} />
        </div>
      ))}
      {review.asked > review.answered && !finished && <p class="muted">waiting for the agent</p>}
      {!finished && (
        <div class="ask">
          <textarea
            rows={1}
            aria-label="note to the agent"
            placeholder="ask the agent, this isn't posted"
            value={typing}
            onInput={(event) => send({ number, typing: event.currentTarget.value })}
            onKeyDown={(event) => {
              // shift and enter is a new line, and some languages use enter to pick a word
              if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
              event.preventDefault();
              if (!event.repeat) ask();
            }}
          />
          <button disabled={!typing.trim()} onClick={ask}>
            send
          </button>
        </div>
      )}
    </div>
  );
}

// every button which decides a PR, and the comment to post with it
function Decide({ pr, review, send }: { pr: PR; review: Review; send: Send }) {
  const { number } = pr;
  const { action, post } = review;
  const approve = () => send({ number, action, post, approve: true, head: pr.headRefOid });
  if (review.status === "done" || review.status === "running") return null;
  return (
    <div class="decide">
      <div class="actions">
        {(["merge", "close", "skip"] as const).map((choice) => (
          <button class={choice} aria-pressed={choice === action} onClick={() => choice !== action && send({ number, action: choice })}>
            {choice}
          </button>
        ))}
        {review.status === "queued" ? (
          <button onClick={() => send({ number, approve: false })}>undo approval</button>
        ) : (
          <button class="primary" disabled={action === "skip"} onClick={approve}>
            approve {action}
          </button>
        )}
      </div>
      {action !== "skip" && (
        <textarea
          aria-label="public comment"
          placeholder="public comment, empty posts nothing"
          value={post}
          onInput={(event) => send({ number, post: event.currentTarget.value })}
        />
      )}
    </div>
  );
}

// what the author and everyone else said about it
function About({ pr }: { pr: PR }) {
  const remarks = [...pr.comments, ...pr.reviews].filter((remark) => remark.body);
  return (
    <div class="about">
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
      <Prose text={pr.body || "no description"} />
      {remarks.map((remark) => (
        <div class="remark">
          <b>{remark.author?.login ?? "ghost"}</b>
          <Prose text={remark.body} />
        </div>
      ))}
    </div>
  );
}

// one PR fills the screen, with what was said beside the code it's about
function Card(props: { pr: PR; duplicate: boolean; review: Review; send: Send }) {
  const { pr, review, send } = props;
  const waiting = review.asked > review.answered && review.status === "";
  // most of a diff is usually tests, so the library goes first
  const [library, others] = useMemo(() => {
    const files = parse(pr.diff);
    const shipped = (file: File) => file.path.startsWith("trimesh/");
    return [files.filter(shipped), files.filter((file) => !shipped(file))];
  }, [pr]);
  const total = (key: "added" | "removed") => library.reduce((sum, file) => sum + file[key], 0);
  const status = waiting ? "waiting" : review.status;
  // only redraw a PR which changed, as typing redraws the page
  const card = () => (
    <article class={`${props.duplicate ? "duplicate" : ""} ${status}`}>
      <div class="row">
        <span class="number">#{pr.number}</span>
        <span class="size">
          <Size added={total("added")} removed={total("removed")} /> of <Size added={pr.additions} removed={pr.deletions} />
        </span>
        <span class={`chip ${review.action}`}>
          {status && (status === "queued" ? "approved " : `${status} `)}
          {review.summary ? review.action : "unreviewed"}
        </span>
        <span class="note"><Inline text={review.summary || pr.title} /></span>
      </div>
      {review.error && <p class="error">{review.error}</p>}
      <div class="sides">
        <div class="brief" tabIndex={0}>
          <Prose text={review.review || "not reviewed yet"} />
          <Decide pr={pr} review={review} send={send} />
          <Chat review={review} send={send} />
          <About pr={pr} />
        </div>
        <Changes library={library} others={others} />
      </div>
    </article>
  );
  return useMemo(card, [pr, review, props.duplicate]);
}

function Footer({ data }: { data: Data }) {
  const decided = data.reviews.filter((r) => r.status).length;
  const next = () => {
    const cards = [...document.querySelectorAll("article:not(.queued, .running, .done)")];
    // the first one below the top of the screen, or start over
    const below = cards.find((card) => card.getBoundingClientRect().top > 20);
    (below ?? cards[0])?.scrollIntoView();
  };
  return (
    <footer>
      <span class="muted">
        {decided} of {data.reviews.length} decided, merging into <code>{data.branch}</code>
      </span>
      <button onClick={next}>scroll to next decision</button>
    </footer>
  );
}

function App({ initial }: { initial: Data }) {
  const [data, setData] = useState(initial);
  const [error, setError] = useState("");
  const [, redraw] = useState(0);
  const merge = (state: State) =>
    setData((old) => {
      // reviews which are the same stay the same object, so they aren't redrawn
      const before = new Map(old.reviews.map((r) => [JSON.stringify(r), r]));
      return { ...old, ...state, reviews: state.reviews.map((r) => before.get(JSON.stringify(r)) ?? r) };
    });

  // the agent's answers and how merging went, both from this machine
  useEffect(() => {
    const poll = async () => {
      const before = changes;
      try {
        const state = await (await fetch("/state.json", { signal: AbortSignal.timeout(5000) })).json();
        // this may be from before something which changed while it loaded
        if (before === changes && !queue.length) merge(state);
        setError((old) => (old === STOPPED ? "" : old));
      } catch {
        setError(STOPPED);
      }
      setTimeout(poll, 2000);
    };
    setTimeout(poll, 2000);
  }, []);

  // one at a time, so an older change can't replace a newer one
  const saving = useRef(false);
  const save = async () => {
    if (saving.current) return;
    saving.current = true;
    while (queue.length) {
      const change = queue[0];
      try {
        const response = await fetch("/edit", { method: "POST", body: JSON.stringify(change) });
        const result = await response.json();
        if (response.ok) merge(result);
        setError(response.ok ? "" : result.error);
      } catch {
        setError(STOPPED);
        await new Promise((resolve) => setTimeout(resolve, 1000));
        continue;
      }
      queue.shift();
      redraw((n) => n + 1);
    }
    saving.current = false;
  };
  const send: Send = (change) => {
    changes += 1;
    const last = queue.at(-1);
    // typing replaces a draft which hasn't started saving
    if (queue.length > 1 && last && last.number === change.number && isDraft(last) && isDraft(change)) {
      queue[queue.length - 1] = { ...last, ...change };
    } else queue.push(change);
    redraw((n) => n + 1);
    save();
  };
  const shown: Data = {
    ...data,
    reviews: data.reviews.map((r) => queue.filter((edit) => edit.number === r.number).reduce(preview, r)),
  };

  // already best first, with duplicates after the PR they repeat
  const reviews = shown.reviews.filter((r) => r.number in data.prs);
  const groups = new Map<number, Review[]>();
  for (const r of reviews) {
    const best = r.duplicate_of || r.number;
    groups.set(best, [...(groups.get(best) ?? []), r]);
  }
  return (
    <>
      <main>
        <header>
          <h1>Trimesh Merge Review Dashboard</h1>
          <p>
            Every open trimesh PR that isn't yours, ranked best first by an agent that read the diffs. Each review says if
            it also ran the code. Scroll the left side for the description and discussion, and the right for the tests. Sizes are
            the library and then the whole PR.
          </p>
          <p>
            This page only saves decisions, it can't change anything on GitHub. Merges go into <code>{data.branch}</code>, not{" "}
            <code>main</code>.
          </p>
        </header>
        <div class="cards">
        {[...groups.values()].map((group) => (
          <div class="group">
            {group.map((r, index) => (
              <Card key={r.number} pr={data.prs[r.number]} review={r} duplicate={index > 0} send={send} />
            ))}
          </div>
        ))}
        </div>
      </main>
      {error && <p class="toast error">{error}</p>}
      <Footer data={shown} />
    </>
  );
}

const initial: Data = await (await fetch("/data.json")).json();
render(<App initial={initial} />, document.getElementById("root")!);
