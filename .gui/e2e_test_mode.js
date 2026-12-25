"use strict";

(function () {
	if (window.OMNIOPT_E2E) {
		return;
	}

	var actions = [];
	window.__OMNIOPT_E2E_ACTIONS = actions;

	function ensureNode(id, css) {
		var node = document.getElementById(id);
		if (!node) {
			node = document.createElement("div");
			node.id = id;
			node.style.cssText = css;
			document.body.appendChild(node);
		}
		return node;
	}

	function positionOverlay(el, label) {
		if (!el || !el.getBoundingClientRect) {
			return;
		}
		var rect = el.getBoundingClientRect();
		var cursor = ensureNode(
			"omniopt-e2e-cursor",
			"position:fixed;z-index:2147483647;pointer-events:none;width:14px;height:14px;border:2px solid #e11d48;border-radius:50%;background:rgba(225,29,72,0.25);transition:all 60ms linear;"
		);
		cursor.style.left = Math.max(0, rect.left + rect.width / 2 - 7) + "px";
		cursor.style.top = Math.max(0, rect.top + rect.height / 2 - 7) + "px";
		cursor.setAttribute("data-label", label === undefined || label === null ? "" : String(label));

		var activity = ensureNode(
			"omniopt-e2e-activity",
			"position:fixed;right:12px;bottom:12px;z-index:2147483647;pointer-events:none;max-width:420px;padding:6px 10px;border-radius:8px;background:rgba(15,23,42,0.9);color:#fff;font:12px/1.4 monospace;"
		);
		var labelText = label === undefined || label === null ? "" : String(label);
		activity.textContent = (labelText ? labelText + " | " : "") + actions.length + " actions";
	}

	function resolveTarget(target) {
		if (!target) {
			return null;
		}
		if (typeof target === "string") {
			return document.querySelector(target);
		}
		if (target instanceof Element) {
			return target;
		}
		return null;
	}

	function findByText(text, root) {
		if (text === undefined || text === null) {
			return null;
		}
		var needle = String(text).trim();
		if (needle === "") {
			return null;
		}
		var scope = root || document.body;
		if (!scope) {
			return null;
		}
		var nodes = scope.querySelectorAll("h1,h2,h3,h4,h5,h6,p,span,div,button,a,label,li,td,th,code,pre,strong,b");
		var best = null;
		for (var i = 0; i < nodes.length; i++) {
			var node = nodes[i];
			if (!node.textContent || node.textContent.indexOf(needle) === -1) {
				continue;
			}
			if (node.closest && node.closest("script,style,noscript")) {
				continue;
			}
			var rect = node.getBoundingClientRect();
			if (rect.width === 0 && rect.height === 0) {
				continue;
			}
			if (!best || node.textContent.length < best.textContent.length) {
				best = node;
			}
		}
		return best;
	}

	function click(target, label) {
		var el = resolveTarget(target);
		if (!el) {
			throw new Error("OMNIOPT_E2E.click: target not found");
		}
		if (el.disabled) {
			throw new Error("OMNIOPT_E2E.click: target is disabled");
		}
		positionOverlay(el, label || "click");
		actions.push({
			type: "click",
			target: typeof target === "string" ? target : (el.id || el.tagName),
			label: label || ""
		});
		if (typeof el.click === "function") {
			el.click();
		} else {
			el.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true, view: window }));
		}
		return true;
	}

	function fill(target, value, label) {
		var el = resolveTarget(target);
		if (!el) {
			throw new Error("OMNIOPT_E2E.fill: target not found");
		}
		if (el.disabled || el.readOnly) {
			throw new Error("OMNIOPT_E2E.fill: target is not editable");
		}
		positionOverlay(el, label || "fill");
		actions.push({
			type: "fill",
			target: typeof target === "string" ? target : (el.id || el.tagName),
			label: label || ""
		});
		el.focus();
		if (el.type === "checkbox" || el.type === "radio") {
			el.checked = !!value;
		} else {
			el.value = value === undefined || value === null ? "" : String(value);
		}
		el.dispatchEvent(new Event("input", { bubbles: true }));
		el.dispatchEvent(new Event("change", { bubbles: true }));
		return true;
	}

	function search(term) {
		var input = document.querySelector("#search");
		if (!input) {
			throw new Error("OMNIOPT_E2E.search: #search not found");
		}
		fill(input, term, "search");
		if (typeof window.start_search === "function") {
			window.start_search();
		}
		return true;
	}

	function exerciseControls(rootSelector) {
		var scope = typeof rootSelector === "string" && rootSelector
			? document.querySelector(rootSelector)
			: (rootSelector && rootSelector.querySelectorAll ? rootSelector : document);
		if (!scope) {
			return { fields: 0, clicked: 0 };
		}
		var selector = "input:not([type=hidden]):not([type=file]):not([type=submit]):not([type=reset]),select,textarea";
		var controls = Array.prototype.slice.call(scope.querySelectorAll(selector));
		var fields = 0;
		var clicked = 0;
		controls.forEach(function (el) {
			if (el.disabled || el.readOnly) {
				return;
			}
			var rect = el.getBoundingClientRect();
			if (rect.width === 0 && rect.height === 0) {
				return;
			}
			if (el.closest && el.closest("[aria-hidden='true']")) {
				return;
			}
			fields += 1;
			try {
				positionOverlay(el, "exercise");
				actions.push({
					type: "exercise",
					target: el.id || el.name || el.tagName,
					label: "exercise"
				});
				el.focus();
				if (el.type === "checkbox" || el.type === "radio") {
					el.checked = !el.checked;
				}
				el.dispatchEvent(new Event("input", { bubbles: true }));
				el.dispatchEvent(new Event("change", { bubbles: true }));
				clicked += 1;
			} catch (error) {
				console.debug("OMNIOPT_E2E.exerciseControls:", error);
			}
		});
		return { fields: fields, clicked: clicked };
	}

	window.OMNIOPT_E2E = {
		version: "1.0",
		actions: actions,
		click: click,
		fill: fill,
		findByText: findByText,
		overlay: positionOverlay,
		search: search,
		exerciseControls: exerciseControls
	};
})();
