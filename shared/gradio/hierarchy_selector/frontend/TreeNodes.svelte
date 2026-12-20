<!-- Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt) -->
<script>
	export let folders = [];
	export let items = [];
	export let depth = 0;
	export let expanded;
	export let value;
	export let covered = false;
	export let checkedLeaves = null;
	export let folderStates = null;
	export let checkboxes = false;
	export let toggleItem;
	export let toggleFolder;
	export let toggleFolderSelection;
	export let valueForItem;
	export let valueForFolder;
	export let labelForItem;

	function folderLabel(folder) {
		return String(folder.name || folder.path || "");
	}

	function folderPath(folder) {
		return String(folder.path || folder.name || "");
	}
</script>

{#each folders as folder (folderPath(folder))}
	{@const path = folderPath(folder)}
	{@const folderValue = valueForFolder(folder)}
	{@const state = folderStates?.[folderValue]}
	{@const selected = state ? state.all : folderValue !== "" && value.includes(folderValue)}
	{@const partial = state?.partial}
	<div
		class="hierarchy-row hierarchy-folder"
		class:hierarchy-row-check={checkboxes}
		class:hierarchy-folder-selected={selected}
		style:padding-left={`${depth * 18 + 6}px`}
		role="button"
		tabindex="0"
		title={folderLabel(folder)}
		on:click={() => toggleFolder(path)}
		on:keydown={(event) => {
			if (event.key === "Enter" || event.key === " ") {
				event.preventDefault();
				toggleFolder(path);
			}
		}}
	>
		<svg class="hierarchy-twist" class:hierarchy-twist-open={expanded.has(path)} viewBox="0 0 16 16" aria-hidden="true">
			<path d="M6 4.5L10 8l-4 3.5" />
		</svg>
		{#if checkboxes && folderValue === ""}
			<span></span>
		{:else if checkboxes}
			<button
				type="button"
				class="hierarchy-check"
				class:hierarchy-check-on={selected}
				class:hierarchy-check-partial={partial}
				class:hierarchy-check-covered={covered && !selected}
				aria-pressed={partial ? "mixed" : selected}
				aria-disabled={covered && !selected}
				aria-label={`Select all of ${folderLabel(folder)}`}
				title={covered && !selected ? "Included by a selected folder" : `Select all of ${folderLabel(folder)}`}
				on:click|stopPropagation={() => toggleFolderSelection(folder, covered)}
				on:keydown|stopPropagation={() => {}}
			>
				<svg viewBox="0 0 16 16" aria-hidden="true"><path d={partial ? "M3.5 8h9" : "M3.5 8.3l3 3 6-6.6"} /></svg>
			</button>
		{/if}
		<svg class="hierarchy-icon hierarchy-folder-icon" viewBox="0 0 20 20" aria-hidden="true">
			<path d="M2.75 6.25h5.4l1.55 1.7h7.55c.55 0 1 .45 1 1v6.3c0 .55-.45 1-1 1H2.75c-.55 0-1-.45-1-1v-8c0-.55.45-1 1-1Z" />
			<path d="M2.25 7.95V5.6c0-.55.45-1 1-1h4.5l1.35 1.65" />
		</svg>
		<span class="hierarchy-name">{folderLabel(folder)}</span>
	</div>
	{#if expanded.has(path)}
		<svelte:self
			folders={folder.folders || []}
			items={folder.items || []}
			depth={depth + 1}
			{expanded}
			{value}
			{checkedLeaves}
			{folderStates}
			covered={checkedLeaves ? false : covered || selected}
			{checkboxes}
			{toggleItem}
			{toggleFolder}
			{toggleFolderSelection}
			{valueForItem}
			{valueForFolder}
			{labelForItem}
		/>
	{/if}
{/each}

{#each items as item (valueForItem(item))}
	{@const selected = checkedLeaves ? checkedLeaves.has(valueForItem(item)) : value.includes(valueForItem(item))}
	<div
		class="hierarchy-row hierarchy-item"
		class:hierarchy-row-check={checkboxes}
		class:hierarchy-item-selected={selected}
		class:hierarchy-item-covered={covered && !selected}
		style:padding-left={`${depth * 18 + 6}px`}
		title={covered && !selected ? "Included by a selected folder" : labelForItem(item)}
		role="button"
		tabindex="0"
		aria-pressed={selected}
		on:click={() => toggleItem(item, covered)}
		on:keydown={(event) => {
			if (event.key === "Enter" || event.key === " ") {
				event.preventDefault();
				toggleItem(item, covered);
			}
		}}
	>
		<span class="hierarchy-twist-spacer"></span>
		{#if checkboxes}
			<span class="hierarchy-check" class:hierarchy-check-on={selected} class:hierarchy-check-covered={covered && !selected} aria-hidden="true">
				<svg viewBox="0 0 16 16"><path d="M3.5 8.3l3 3 6-6.6" /></svg>
			</span>
		{/if}
		<svg class="hierarchy-icon hierarchy-item-icon" viewBox="0 0 20 20" aria-hidden="true">
			<path d="M5.25 2.75h6.05L15.75 7.2v10.05H5.25V2.75Z" />
			<path d="M11.25 2.95V7.3h4.3" />
		</svg>
		<span class="hierarchy-name">{labelForItem(item)}</span>
	</div>
{/each}

<style>
	.hierarchy-row {
		display: grid;
		grid-template-columns: 16px 20px minmax(0, 1fr);
		column-gap: 7px;
		align-items: center;
		min-height: 28px;
		box-sizing: border-box;
		border-radius: var(--radius-sm);
		color: var(--body-text-color);
		font-size: var(--text-md, var(--text-sm));
		line-height: 1.12;
		user-select: none;
		padding-right: 4px;
		transition: background-color 120ms ease, color 120ms ease, opacity 120ms ease;
	}

	.hierarchy-row-check {
		grid-template-columns: 16px 16px 20px minmax(0, 1fr);
	}

	.hierarchy-row:hover {
		background: var(--background-fill-secondary);
	}

	.hierarchy-folder {
		cursor: pointer;
		font-style: italic;
		font-weight: 400;
	}

	.hierarchy-twist {
		width: 16px;
		height: 16px;
		color: var(--body-text-color-subdued);
		stroke: currentColor;
		stroke-width: 1.8;
		stroke-linecap: round;
		stroke-linejoin: round;
		fill: none;
		transition: transform 120ms ease;
	}

	.hierarchy-twist-open {
		transform: rotate(90deg);
	}

	.hierarchy-twist-spacer {
		width: 16px;
		height: 16px;
	}

	.hierarchy-icon {
		width: 18px;
		height: 18px;
		color: var(--body-text-color-subdued);
		stroke: currentColor;
		stroke-width: 1.5;
		stroke-linecap: round;
		stroke-linejoin: round;
		fill: none;
	}

	.hierarchy-item-icon {
		width: 17px;
	}

	.hierarchy-name {
		min-width: 0;
		flex: 1 1 auto;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.hierarchy-item {
		cursor: pointer;
	}

	.hierarchy-item-covered {
		cursor: default;
	}

	.hierarchy-item-selected {
		color: var(--body-text-color);
	}

	.hierarchy-item-selected .hierarchy-name,
	.hierarchy-folder-selected .hierarchy-name {
		font-weight: 700;
	}
</style>
