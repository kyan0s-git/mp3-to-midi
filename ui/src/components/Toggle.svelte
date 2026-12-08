<script lang="ts">
  interface Props {
    checked: boolean;
    label: string;
    hint?: string;
  }
  let { checked = $bindable(), label, hint }: Props = $props();
  const id = `t${Math.random().toString(36).slice(2, 8)}`;
</script>

<div class="toggle">
  <div class="text">
    <label for={id} id={`${id}-l`} class="label">{label}</label>
    {#if hint}<span class="hint" id={`${id}-h`}>{hint}</span>{/if}
  </div>
  <button
    {id}
    type="button"
    role="switch"
    aria-checked={checked}
    aria-labelledby={`${id}-l`}
    aria-describedby={hint ? `${id}-h` : undefined}
    onclick={() => (checked = !checked)}
  >
    <span></span>
  </button>
</div>

<style>
  .toggle {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
  }
  .text {
    display: flex;
    flex-direction: column;
  }
  .label {
    cursor: pointer;
  }
  button {
    flex: none;
    position: relative;
    width: 32px;
    height: 20px;
    padding: 0;
    border: 0;
    border-radius: 10px;
    background: var(--raised-2);
    transition: background-color var(--fast) var(--ease);
  }
  span {
    position: absolute;
    top: 2px;
    left: 2px;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: #fff;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.2);
    transition: transform var(--med) var(--ease);
  }
  button[aria-checked="true"] {
    background: var(--accent);
  }
  button[aria-checked="true"] span {
    transform: translateX(12px);
  }
</style>
