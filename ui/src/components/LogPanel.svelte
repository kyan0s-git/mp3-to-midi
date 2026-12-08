<script lang="ts">
  import type { PipelineEvent } from "../lib/types";

  interface Props {
    events: PipelineEvent[];
    start?: number | null;
    follow?: boolean;
  }
  let { events, start = null, follow = true }: Props = $props();
  let box: HTMLDivElement;

  const lines = $derived(
    events.filter((e) => e.type === "log" || e.type === "stage" || (e.type === "status" && e.status === "error")),
  );

  function stamp(t?: number): string {
    if (!t || !start) return "";
    const s = Math.max(0, (t - start) / 1000);
    return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
  }

  $effect(() => {
    void lines.length;
    if (follow && box) box.scrollTop = box.scrollHeight;
  });
</script>

<div class="log" bind:this={box} role="log" aria-label="Pipeline log">
  {#each lines as e, i (i)}
    <div class="line" class:stage={e.type === "stage"} class:warn={e.type === "log" && e.level === "warn"} class:err={e.type === "status"}>
      <span class="t">{stamp(e.t)}</span>
      <span class="m">
        {#if e.type === "stage"}{e.name}{:else if e.type === "log"}{e.message}{:else if e.type === "status"}{e.message ?? "failed"}{/if}
      </span>
    </div>
  {/each}
  {#if lines.length === 0}<div class="line"><span class="t"></span><span class="m muted">Waiting for the first stage</span></div>{/if}
</div>

<style>
  .log {
    max-height: 320px;
    overflow: auto;
    padding: 12px 0;
    border-radius: var(--r-lg);
    background: var(--bg-deep);
    border: 1px solid var(--line);
    font-family: var(--font-mono);
    font-size: 12px;
    line-height: 20px;
  }
  .line {
    display: grid;
    grid-template-columns: 64px minmax(0, 1fr);
    padding: 0 16px;
    color: var(--text-2);
  }
  .t {
    color: var(--text-3);
  }
  .m {
    white-space: pre-wrap;
    word-break: break-word;
  }
  .stage .m {
    color: var(--text);
    font-weight: 500;
  }
  .stage:not(:first-child) {
    margin-top: 8px;
  }
  .warn .m {
    color: var(--accent-ink);
  }
  .err .m {
    color: var(--negative);
  }
  .muted {
    color: var(--text-3);
  }
</style>
