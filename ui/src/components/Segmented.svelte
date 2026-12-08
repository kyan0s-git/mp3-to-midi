<script lang="ts" generics="T extends string">
  interface Props {
    options: { value: T; label: string }[];
    value: T;
    label: string;
    onchange?: (v: T) => void;
  }
  let { options, value = $bindable(), label, onchange }: Props = $props();

  function key(e: KeyboardEvent, i: number) {
    const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!d) return;
    e.preventDefault();
    const n = options[(i + d + options.length) % options.length];
    value = n.value;
    onchange?.(n.value);
    const el = (e.currentTarget as HTMLElement).parentElement?.children[(i + d + options.length) % options.length] as HTMLElement;
    el?.focus();
  }
</script>

<div class="seg" role="radiogroup" aria-label={label} style={`--n:${options.length}`}>
  {#each options as o, i (o.value)}
    <button
      type="button"
      role="radio"
      aria-checked={value === o.value}
      tabindex={value === o.value ? 0 : -1}
      onclick={() => {
        value = o.value;
        onchange?.(o.value);
      }}
      onkeydown={(e) => key(e, i)}>{o.label}</button
    >
  {/each}
</div>

<style>
  .seg {
    display: grid;
    grid-template-columns: repeat(var(--n), minmax(0, 1fr));
    gap: 2px;
    padding: 2px;
    border-radius: var(--r-md);
    background: var(--raised);
  }
  button {
    height: 32px;
    padding: 0 8px;
    border: 0;
    border-radius: var(--r-sm);
    background: transparent;
    color: var(--text-2);
    font-size: 13px;
    font-weight: 500;
    transition:
      background-color var(--fast) var(--ease),
      color var(--fast) var(--ease);
  }
  button:hover {
    color: var(--text);
  }
  button[aria-checked="true"] {
    background: var(--card);
    color: var(--text);
    box-shadow:
      var(--shadow-sm),
      inset 0 0 0 1px var(--line);
  }
</style>
