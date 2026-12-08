<script lang="ts">
  import { Plus, Trash2 } from "@lucide/svelte";
  import { app } from "../lib/store.svelte";
  import { api, fmtDate, keyName } from "../lib/api";
  import type { JobMeta } from "../lib/types";

  let menuOpen = $state(false);

  function meta(j: JobMeta): string {
    if (j.status === "queued") return "Waiting";
    if (j.status === "running") return "Transcribing";
    if (j.status === "error") return "Failed";
    const s = j.summary;
    const parts = s?.parts?.filter((p) => p.role !== "melody").length ?? 0;
    return [s?.key ? keyName(s.key) : null, parts ? `${parts} parts` : null].filter(Boolean).join(" · ");
  }

  async function remove(e: MouseEvent, j: JobMeta) {
    e.preventDefault();
    e.stopPropagation();
    if (!confirm(`Delete “${j.name}” and its MIDI files?`)) return;
    try {
      await api.remove(j.id);
      app.jobs = app.jobs.filter((x) => x.id !== j.id);
      if (app.route.view === "job" && app.route.id === j.id) app.go("#/new");
    } catch (err) {
      alert((err as Error).message);
    }
  }

  const activeId = $derived(app.route.view === "job" ? app.route.id : null);
  const workerLine = $derived(
    app.health == null ? "" : app.health.python ? "Neural models ready" : "Built-in DSP only",
  );
</script>

<aside class:open={menuOpen}>
  <div class="top">
    <a class="brand" href="#/new" onclick={() => (menuOpen = false)}>
      <svg class="mark" viewBox="0 0 20 20" aria-hidden="true">
        <rect x="2" y="11" width="6" height="3" rx="1.5" />
        <rect x="6" y="7" width="8" height="3" rx="1.5" />
        <rect x="12" y="3" width="6" height="3" rx="1.5" class="hi" />
      </svg>
      <span>mp3 to midi</span>
    </a>
    <button class="icon-btn menu" aria-label="Show history" aria-expanded={menuOpen} onclick={() => (menuOpen = !menuOpen)}>
      <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M2 4h12M2 8h12M2 12h12" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" /></svg>
    </button>
  </div>

  <div class="body">
    <a class="btn btn-secondary new" href="#/new" class:current={app.route.view === "new"} onclick={() => (menuOpen = false)}>
      <Plus size={16} strokeWidth={1.5} />
      New transcription
    </a>

    <nav aria-label="Transcriptions">
      <div class="section">Recent</div>
      {#if app.jobs.length === 0}
        <p class="empty">Your transcriptions will be listed here</p>
      {:else}
        <ul>
          {#each app.jobs as j (j.id)}
            <li>
              <a href={`#/job/${j.id}`} class="row" class:active={activeId === j.id} onclick={() => (menuOpen = false)}>
                <span class="dot" data-status={j.status} aria-hidden="true"></span>
                <span class="text">
                  <span class="name" title={j.name}>{j.name}</span>
                  <span class="sub">{meta(j)}</span>
                </span>
                <span class="when meta">{fmtDate(j.created)}</span>
                {#if j.status !== "running"}
                  <button class="del" aria-label={`Delete ${j.name}`} onclick={(e) => remove(e, j)}>
                    <Trash2 size={16} strokeWidth={1.5} />
                  </button>
                {/if}
              </a>
            </li>
          {/each}
        </ul>
      {/if}
    </nav>

    <footer class="meta">
      {#if workerLine}<span>{workerLine}</span>{/if}
      {#if app.health}<span>v{app.health.version}</span>{/if}
    </footer>
  </div>
</aside>

<style>
  aside {
    position: sticky;
    top: 0;
    height: 100vh;
    display: flex;
    flex-direction: column;
    background: var(--bg-deep);
    border-right: 1px solid var(--line);
  }
  .top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    height: 64px;
    padding: 0 16px 0 20px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    text-decoration: none;
    font-family: var(--font-display);
    font-size: 18px;
    font-weight: 500;
    font-variation-settings: "opsz" 36;
  }
  .mark {
    width: 20px;
    height: 20px;
    fill: var(--text);
  }
  .mark .hi {
    fill: var(--accent);
  }
  .menu {
    display: none;
  }
  .body {
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
    padding: 0 12px 16px;
  }
  .new {
    justify-content: flex-start;
    padding: 0 12px;
    gap: 10px;
  }
  .new.current {
    background: var(--card);
  }
  nav {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    margin: 0 -4px;
    padding: 0 4px;
  }
  .section {
    margin: 24px 8px 8px;
    font-size: 12px;
    line-height: 16px;
    color: var(--text-3);
  }
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .row {
    position: relative;
    display: grid;
    grid-template-columns: 16px minmax(0, 1fr) auto;
    align-items: center;
    column-gap: 4px;
    min-height: 48px;
    padding: 6px 8px 6px 4px;
    border-radius: var(--r-md);
    text-decoration: none;
    transition: background-color var(--fast) var(--ease);
  }
  .row:hover {
    background: var(--raised);
  }
  .row.active {
    background: var(--card);
    box-shadow:
      var(--shadow-sm),
      inset 0 0 0 1px var(--line);
  }
  .dot {
    justify-self: center;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: transparent;
  }
  .dot[data-status="running"] {
    background: var(--accent);
  }
  .dot[data-status="queued"] {
    background: var(--text-3);
  }
  .dot[data-status="error"] {
    background: var(--negative);
  }
  .text {
    display: flex;
    flex-direction: column;
    min-width: 0;
  }
  .name {
    font-size: 14px;
    line-height: 20px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .sub {
    font-size: 12px;
    line-height: 16px;
    color: var(--text-3);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .when {
    align-self: start;
    padding-top: 2px;
    transition: opacity var(--fast) var(--ease);
  }
  .del {
    position: absolute;
    right: 4px;
    top: 50%;
    transform: translateY(-50%);
    display: grid;
    place-items: center;
    width: 28px;
    height: 28px;
    padding: 0;
    border: 0;
    border-radius: var(--r-sm);
    background: transparent;
    color: var(--text-3);
    opacity: 0;
    transition:
      opacity var(--fast) var(--ease),
      background-color var(--fast) var(--ease),
      color var(--fast) var(--ease);
  }
  .row:hover .del,
  .del:focus-visible {
    opacity: 1;
  }
  .row:hover .when {
    opacity: 0;
  }
  .del:hover {
    background: var(--raised-2);
    color: var(--negative);
  }
  .empty {
    margin: 0 8px;
    font-size: 13px;
    color: var(--text-3);
  }
  footer {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    padding: 12px 8px 0;
    border-top: 1px solid var(--line);
  }

  @media (max-width: 860px) {
    aside {
      position: static;
      height: auto;
      border-right: 0;
      border-bottom: 1px solid var(--line);
    }
    .top {
      height: 56px;
      padding: 0 8px 0 16px;
    }
    .menu {
      display: inline-grid;
    }
    .body {
      display: none;
      padding: 0 12px 16px;
    }
    aside.open .body {
      display: flex;
    }
    .del {
      opacity: 1;
    }
    .when {
      display: none;
    }
  }
</style>
