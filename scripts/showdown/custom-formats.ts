// Formats added to the local simulator by scripts/setup_showdown.sh, which
// copies this file to vendor/pokemon-showdown/config/custom-formats.ts.
//
// [Gen 9] Paired Random Battle is Gen 9 Random Battle with one difference:
// the players bring their teams instead of the server generating them. The
// teams come from the simulator's own random-battle generator
// (psbot.evaluation.paired), so the sets are the same; what changes is that a
// team pair can be played twice with the sides swapped. Everything else is
// the Random Battle ruleset: no team preview, the same clauses and mods.
// 'Obtainable' is left out because random-battle sets are not always
// obtainable in the ordinary sense (that is why Random Battle generates
// them server-side and never validates them).

export const Formats: import('../sim/dex-formats').FormatList = [
	{
		section: "PS-Bot",
	},
	{
		name: "[Gen 9] Paired Random Battle",
		desc: `Gen 9 Random Battle with player-supplied teams from the random-battle generator.`,
		mod: 'gen9',
		searchShow: false,
		rated: false,
		ruleset: ['Species Clause', 'HP Percentage Mod', 'Cancel Mod', 'Sleep Clause Mod', 'Illusion Level Mod'],
	},
];
