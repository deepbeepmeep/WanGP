<!-- Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt) -->
<script>
	export let popup;
	export let name;
	export let closePanel;

	function showHelp(event) {
		closePanel();
		window.wangpModelInfo.open(event.currentTarget);
	}
</script>

<span class="item-help">
	<button type="button" class="wangp-context-tool wangp-context-tool-info"
		data-wangp-model-info-open={popup} aria-label={`About ${name}`} title={`About ${name}`}
		on:keydown|stopPropagation on:click|stopPropagation={showHelp}>i</button>
</span>

<style>
	.item-help {
		margin-inline-start: 6px;
		vertical-align: middle;
	}
</style>
