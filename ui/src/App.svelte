<script lang="ts">
  import { onMount } from "svelte";
  import { app } from "./lib/store.svelte";
  import Sidebar from "./components/Sidebar.svelte";
  import NewJob from "./components/NewJob.svelte";
  import JobView from "./components/JobView.svelte";

  onMount(() => {
    app.init();
  });
</script>

<div class="shell">
  <Sidebar />
  <main>
    {#if app.serverDown}
      <div class="offline" role="status">
        Can't reach the app server. Start it with <code>mp3-to-midi-app</code> and this page reconnects on its own
      </div>
    {/if}
    {#if app.route.view === "job"}
      {#key app.route.id}
        <JobView id={app.route.id} />
      {/key}
    {:else}
      <NewJob />
    {/if}
  </main>
</div>

<style>
  .shell {
    display: grid;
    grid-template-columns: 264px minmax(0, 1fr);
    min-height: 100vh;
  }
  main {
    min-width: 0;
  }
  .offline {
    margin: 16px 32px 0;
    padding: 12px 16px;
    border-radius: var(--r-lg);
    background: var(--negative-soft);
    color: var(--text);
    font-size: 13px;
  }
  .offline code {
    font-family: var(--font-mono);
    font-size: 12px;
  }
  @media (max-width: 860px) {
    .shell {
      grid-template-columns: 1fr;
    }
  }
</style>
