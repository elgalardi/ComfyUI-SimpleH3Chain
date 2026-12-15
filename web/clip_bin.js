import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

// Simple H3 Clip Bin: every clip of every run, with a player each. Pick the good ones in the order they should
// play, then Assemble joins them into one final video and deletes all clips of the bin (after a confirmation).
const NODE = "SimpleH3ClipBin";
const FINAL_PICK = "final:";  // a final can be picked too, so it grows with the clips made after it

const STYLE = `
.h3bin{display:flex;flex-direction:column;gap:6px;height:100%;box-sizing:border-box;font:12px/1.4 sans-serif;
  color:var(--input-text,#ddd)}
.h3bin-head{display:flex;justify-content:space-between;align-items:center;gap:6px}
.h3bin-note{font-size:11px;opacity:.8}
.h3bin-note.err{color:#ff8a80;opacity:1}
.h3bin-final{border:1px solid #7fd38f;border-radius:6px;padding:4px;background:rgba(127,211,143,.08)}
.h3bin-final video{width:100%;height:200px;object-fit:contain;display:block;background:#000;border-radius:4px}
.h3bin-grid{flex:1 1 0;min-height:120px;overflow-y:auto;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));
  grid-auto-rows:max-content;gap:6px;align-content:start;padding:4px;border-radius:6px;background:var(--comfy-input-bg,#222);
  border:1px solid var(--border-color,#444)}
.h3bin-card{border:2px solid transparent;border-radius:6px;overflow:hidden;min-height:min-content;
  background:var(--comfy-menu-bg,#333)}
.h3bin-card.picked{border-color:#2e8b57}
.h3bin-prompt{font-size:10px;opacity:.75;padding:0 4px 3px;overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
.h3bin-card video{width:100%;display:block;background:#000;aspect-ratio:16/9}
.h3bin-bar{display:flex;align-items:center;gap:4px;padding:3px 4px;font-size:11px}
.h3bin-bar .name{flex:1;opacity:.8;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.h3bin button{cursor:pointer;border:none;border-radius:5px;padding:4px 8px;font:inherit;color:#fff;background:#3b6ea8}
.h3bin button.pick{background:#555}
.h3bin button.pick.on{background:#2e8b57}
.h3bin button.del{background:#6b2a2a;padding:4px 6px}
.h3bin button.go{background:#2e8b57}
.h3bin button.quiet{background:var(--comfy-menu-bg,#444)}
.h3bin button:disabled{opacity:.45;cursor:default}
.h3bin-foot{display:flex;flex-direction:column;gap:4px}
.h3bin-confirm{display:flex;gap:6px;align-items:center;padding:6px;border-radius:6px;background:rgba(200,80,60,.18)}
.h3bin-confirm span{flex:1}
.h3bin-empty{grid-column:1/-1;opacity:.55;text-align:center;padding:16px}
`;

function addStyle() {
    if (document.getElementById("h3bin-style")) return;
    const style = document.createElement("style");
    style.id = "h3bin-style";
    style.textContent = STYLE;
    document.head.appendChild(style);
}

function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
}

function binName(node) {
    return node.widgets?.find(w => w.name === "bin_name")?.value || "";
}

function finalName(node) {
    return node.widgets?.find(w => w.name === "final_name")?.value || "";
}

function viewUrl(item, stamp) {
    const q = new URLSearchParams({filename: item.file || item.filename, subfolder: item.subfolder || "",
                                   type: item.type || "output"});
    if (stamp) q.set("t", String(stamp));
    return api.apiURL(`/view?${q}`);
}

function picks(node) {
    const list = node.properties?.h3bin_pick;
    return Array.isArray(list) ? list : [];
}

function setPicks(node, list) {
    node.properties = node.properties || {};
    node.properties.h3bin_pick = list;
}

function note(node, text, error = false) {
    const ui = node.h3bin;
    ui.note.textContent = text || "";
    ui.note.className = "h3bin-note" + (error ? " err" : "");
}

function render(node) {
    const ui = node.h3bin;
    const data = ui.data || {clips: [], finals: []};
    const present = new Set(data.clips.map(c => c.file).concat(data.finals.map(f => FINAL_PICK + f.path)));
    const picked = picks(node).filter(f => present.has(f));
    setPicks(node, picked);
    ui.count.textContent = `${data.clips.length} clip(s) · ${picked.length} picked`;
    const toggle = file => {
        const list = picks(node);
        const at = list.indexOf(file);
        if (at >= 0) list.splice(at, 1); else list.push(file);
        setPicks(node, list);
        ui.confirming = false;
        render(node);
    };

    ui.finalBox.replaceChildren();
    const last = data.finals[data.finals.length - 1];  // only finals made since ComfyUI started
    const finalPicked = last ? picked.indexOf(FINAL_PICK + last.path) : -1;
    if (last && (last.path !== ui.hiddenFinal || finalPicked >= 0)) {
        ui.finalBox.style.display = "";
        const video = el("video");
        video.controls = true;
        video.preload = "metadata";
        video.src = viewUrl(last);
        const head = el("div", "h3bin-head");
        const hide = el("button", "quiet", "✕");
        hide.title = "Hide the final (the file stays saved).";
        hide.onclick = () => {
            video.pause();
            ui.hiddenFinal = last.path;
            render(node);
        };
        const pickFinal = el("button", "pick" + (finalPicked >= 0 ? " on" : ""), finalPicked >= 0 ? `✓ ${finalPicked + 1}` : "Pick");
        pickFinal.title = "Pick this final to make it longer: Assemble joins it with the clips you pick, in the order picked (usually the final first). The final stays saved.";
        pickFinal.onclick = () => toggle(FINAL_PICK + last.path);
        const label = el("span", "name", `Final: ${last.path} · ${last.duration ? `${Number(last.duration).toFixed(1)}s · ` : ""}${last.method || ""}`);
        label.style.flex = "1";
        head.append(pickFinal, label, hide);
        ui.finalBox.append(head, video);
    } else {
        ui.finalBox.style.display = "none";
    }

    const playing = new Map([...ui.grid.querySelectorAll("video")].map(v => [v.dataset.file, v]));
    ui.grid.replaceChildren();
    if (!data.clips.length) {
        ui.grid.appendChild(el("div", "h3bin-empty", "No clips yet. Each run adds its finished clip here."));
    }
    data.clips.forEach(clip => {  // scene 1 first, newer clips after it
        const order = picked.indexOf(clip.file);
        const card = el("div", "h3bin-card" + (order >= 0 ? " picked" : ""));
        let video = playing.get(clip.file);
        if (!video) {
            video = el("video");
            video.controls = true;
            video.preload = "metadata";
            video.dataset.file = clip.file;
            video.src = viewUrl(clip, clip.stamp);
        }
        const bar = el("div", "h3bin-bar");
        const pick = el("button", "pick" + (order >= 0 ? " on" : ""), order >= 0 ? `✓ ${order + 1}` : "Pick");
        pick.title = "Pick for the final. The final plays the clips in the order you pick them.";
        pick.onclick = () => toggle(clip.file);
        const name = el("span", "name", `${clip.file.replace(/\.mp4$/i, "")}${clip.duration ? ` · ${Number(clip.duration).toFixed(1)}s` : ""}`);
        name.title = `${clip.file} (from ${clip.source || "?"}, ${clip.added || ""})` +
            (clip.prompt ? `\n\n${clip.continue ? "↪ continues" : "✦ new scene"}\n${clip.prompt}` : "");
        const del = el("button", "del", "✕");
        del.title = "Delete this clip.";
        del.onclick = async () => {
            if (del.dataset.armed !== "1") {
                del.dataset.armed = "1";
                del.textContent = "Delete?";
                setTimeout(() => { del.dataset.armed = ""; del.textContent = "✕"; }, 3000);
                return;
            }
            video.pause();
            video.removeAttribute("src");
            video.load();
            await call(node, "/simple_h3/clip_bin/delete", {bin: binName(node), file: clip.file});
        };
        bar.append(pick, name, del);
        card.append(video, bar);
        if (clip.prompt) {  // the chat's prompt that made it (Director Chat)
            const said = el("div", "h3bin-prompt", (clip.continue ? "↪ " : "✦ ") + clip.prompt);
            said.title = clip.prompt;
            card.appendChild(said);
        }
        ui.grid.appendChild(card);
    });

    ui.assemble.disabled = !picked.length || ui.busy;
    const withFinal = picked.some(f => f.startsWith(FINAL_PICK));
    ui.assemble.textContent = ui.busy ? "Joining…" : `Assemble ${picked.length} picked${withFinal ? " (with the final)" : " clip(s)"} → final`;
    ui.confirmBox.style.display = ui.confirming && picked.length && !ui.busy ? "" : "none";
    ui.confirmText.textContent = `Joins ${picked.length} pick(s) in the order picked and saves a new final` +
        (withFinal ? " (the earlier final stays saved)" : "") +
        `. Then ALL ${data.clips.length} clip(s) in this bin are deleted, picked or not.`;
}

async function call(node, url, body) {
    try {
        const r = body
            ? await api.fetchApi(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)})
            : await api.fetchApi(url);
        const data = await r.json();
        if (!data.ok) {
            note(node, data.error || "failed", true);
            return null;
        }
        node.h3bin.data = {clips: data.clips || [], finals: data.finals || []};
        render(node);
        return data;
    } catch (error) {
        note(node, String(error), true);
        return null;
    }
}

function refresh(node) {
    return call(node, `/simple_h3/clip_bin/list?bin=${encodeURIComponent(binName(node))}`);
}

async function assemble(node) {
    const ui = node.h3bin;
    const files = picks(node);
    if (!files.length) return;
    ui.busy = true;
    ui.confirming = false;
    note(node, "Joining the picked clips…");
    for (const v of ui.grid.querySelectorAll("video")) {  // Windows cannot delete a file the browser is playing
        v.pause();
        v.removeAttribute("src");
        v.load();
    }
    render(node);
    const data = await call(node, "/simple_h3/clip_bin/assemble", {bin: binName(node), files, name: finalName(node)});
    ui.busy = false;
    if (data?.result) {
        const r = data.result;
        setPicks(node, []);
        note(node, `Final saved: ${r.relative} (${r.joined} clip(s), ${r.method}). ${r.deleted} clip(s) deleted.` +
                   (r.not_deleted?.length ? ` Could not delete yet: ${r.not_deleted.join(", ")}.` : ""));
    }
    render(node);
}

function build(node) {
    addStyle();
    const root = el("div", "h3bin");
    const head = el("div", "h3bin-head");
    const count = el("b", "", "");
    const reload = el("button", "quiet", "Refresh");
    reload.onclick = () => refresh(node);
    head.append(count, reload);
    const noteEl = el("div", "h3bin-note");
    const finalBox = el("div", "h3bin-final");
    const grid = el("div", "h3bin-grid");
    const foot = el("div", "h3bin-foot");
    const assembleButton = el("button", "go", "Assemble");
    assembleButton.onclick = () => { node.h3bin.confirming = true; render(node); };
    const confirmBox = el("div", "h3bin-confirm");
    const confirmText = el("span");
    const yes = el("button", "go", "Confirm");
    yes.onclick = () => assemble(node);
    const no = el("button", "quiet", "Cancel");
    no.onclick = () => { node.h3bin.confirming = false; render(node); };
    confirmBox.append(confirmText, yes, no);
    foot.append(assembleButton, confirmBox);
    root.append(head, noteEl, finalBox, grid, foot);
    for (const type of ["keydown", "keyup", "keypress"]) root.addEventListener(type, e => e.stopPropagation());
    grid.addEventListener("wheel", e => e.stopPropagation(), {passive: true});
    node.h3bin = {root, count, note: noteEl, finalBox, grid, assemble: assembleButton, confirmBox, confirmText,
                  data: {clips: [], finals: []}, busy: false, confirming: false};
    node.addDOMWidget("clip_bin", "h3bin", root, {serialize: false, getMinHeight: () => 420});
    const binWidget = node.widgets?.find(w => w.name === "bin_name");
    if (binWidget) {
        const original = binWidget.callback;
        let timer = null;
        binWidget.callback = function () {
            const r = original?.apply(this, arguments);
            clearTimeout(timer);
            timer = setTimeout(() => refresh(node), 500);
            return r;
        };
    }
    render(node);
}

app.registerExtension({
    name: "SimpleH3Chain.ClipBin",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = created?.apply(this, arguments);
            build(this);
            if (this.size[0] < 560 || this.size[1] < 720) this.setSize([Math.max(560, this.size[0]), Math.max(720, this.size[1])]);
            setTimeout(() => refresh(this), 0);
            return r;
        };
        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = configured?.apply(this, arguments);
            if (this.h3bin) setTimeout(() => refresh(this), 0);
            return r;
        };
        const executed = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = executed?.apply(this, arguments);
            const state = message?.h3bin?.[0];
            if (state && this.h3bin) {
                this.h3bin.data = {clips: state.clips || [], finals: state.finals || []};
                note(this, state.note || "");
                render(this);
                if ((state.note || "").startsWith("added")) {  // show the clip that just arrived, at the end
                    const grid = this.h3bin.grid;
                    requestAnimationFrame(() => { grid.scrollTop = grid.scrollHeight; });
                }
            }
            return r;
        };
    },
});
