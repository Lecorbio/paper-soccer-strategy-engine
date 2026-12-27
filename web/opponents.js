(function (root) {
  "use strict";

  // Engine keys and replay names are stable. Only labels belong in the UI.
  const players = {
    random: {
      saved: "RandomBot", label: "Random Moves",
      description: "Picks a legal move at random. A good way to learn the angles.",
      icon: "M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2ZM8 8h.6M16 8h.6M12 12h.6M8 16h.6M16 16h.6",
    },
    mcts: {
      saved: "MctsBot", label: "Monte Carlo Tree Search",
      description: "Plays out possible games and compares how often each move wins.",
      icon: "M12 3v5M4 13V8h16v5M12 8v7M8 20v-5h8v5M2 14h4M18 14h4",
    },
    alphaBeta: {
      saved: "AlphaBetaBot", label: "Classic Alpha-Beta",
      description: "Looks ahead one edge at a time and scores positions with hand-written rules.",
      icon: "M3 19 10 12 3 5M10 12h10M16 8l4 4-4 4M12 3l4 4M16 3l-4 4",
    },
    jacekInspired: {
      saved: "JacekInspiredBot", label: "Neural Alpha-Beta",
      description: "Uses the same search as Classic Alpha-Beta, with a neural network scoring the board.",
      icon: "M4 6 12 3 20 12 12 21 4 18 4 6M4 6 12 12 4 18M12 3v18M12 12h8",
    },
    rank5Derived: {
      saved: "Rank5DerivedBot", label: "Full-Turn Alpha-Beta",
      description: "Compares complete rebound chains before choosing the first move.",
      icon: "M3 19 10 12 5 7 10 2 21 13 14 20h7M17 16l4 4-4 3",
    },
    deepTurnSearch: { saved: "DeepTurnSearchBot", label: "Full-Turn Alpha-Beta" },
    relay: {
      saved: "Relay", label: "Neural Best-First Minimax",
      description: "Relay ranks whole turns with a neural network and searches the most promising replies first.",
      icon: "M3 7 12 3 21 12 12 21 3 17 3 7M3 7 12 12 3 17M12 3v18M12 12h9M3 7 12 21M3 17 12 3",
    },
  };
  const presets = {
    standard: ["random", "mcts", "alphaBeta", "jacekInspired", "rank5Derived"],
    codingame: ["relay", "alphaBeta", "mcts", "random"],
  };
  const byName = new Map(Object.entries(players).flatMap(([kind, bot]) => [
    [kind, kind], [bot.saved, kind],
  ]));

  function displayName(name, short = false) {
    const key = byName.get(name);
    if (!key) return name || "Unknown";
    if (key === "relay") return short ? "Relay" : "Neural Best-First Minimax · Relay";
    if (key === "rank5Derived" || key === "deepTurnSearch") {
      return players[key].label + (key === "rank5Derived" ? " · Fast" : " · Expert");
    }
    return players[key].label;
  }

  function resolveKind(key, rules, level, expertAvailable) {
    if (!presets[rules]?.includes(key)) throw new Error("Choose an opponent for these rules.");
    if (key !== "rank5Derived" || level === "fast") return key;
    if (level !== "expert" || !expertAvailable) throw new Error("Expert is unavailable.");
    return "deepTurnSearch";
  }

  function createPicker(form, expertAvailable, initialRules = "standard") {
    const list = form.querySelector("#opponentList");
    const rules = form.elements.namedItem("rules");
    rules.value = initialRules;
    const level = form.elements.namedItem("difficulty");
    const opponent = () => form.elements.namedItem("opponent");
    const selected = { standard: "random", codingame: "relay" };
    const settings = new Map();
    const inputs = ["seedInput", "botIterationsInput", "botDepthInput"]
      .map((id) => form.querySelector("#" + id));
    const defaults = inputs.map((input) => input.value);
    let previous;

    function select() {
      if (previous) settings.set(previous, inputs.map((input) => input.value));
      selected[rules.value] = opponent().value;
      previous = rules.value + "/" + opponent().value;
      (settings.get(previous) || defaults).forEach((value, i) => { inputs[i].value = value; });
    }

    function buildList() {
      list.replaceChildren();
      for (const key of presets[rules.value]) {
        const label = document.createElement("label");
        const radio = document.createElement("input");
        radio.type = "radio";
        radio.name = "opponent";
        radio.value = key;
        radio.checked = key === selected[rules.value];
        const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        svg.setAttribute("viewBox", "0 0 24 24");
        svg.setAttribute("aria-hidden", "true");
        const path = document.createElementNS(svg.namespaceURI, "path");
        path.setAttribute("d", players[key].icon);
        svg.append(path);
        label.append(svg, players[key].label);
        if (key === "relay") {
          const badge = document.createElement("strong");
          badge.textContent = "Relay";
          label.append(badge);
        }
        label.append(radio);
        list.append(label);
      }
      select();
    }

    function updateDetails() {
      const key = opponent().value;
      const full = key === "rank5Derived";
      const contest = rules.value === "codingame";
      form.querySelector("#ruleHelp").textContent = contest
        ? "Own goals count. If the ball gets stuck, the last player to move loses."
        : "Own goals are illegal. If the ball gets stuck, the player due to move loses.";
      form.querySelector("#difficultyField").hidden = !full || !expertAvailable;
      form.querySelector("#relayNote").hidden = key !== "relay";
      const budget = level.value === "expert" ? "400,000" : "50,000";
      form.querySelector("#opponentHelp").textContent = players[key].description +
        (full ? " Up to " + budget + " nodes per turn." : "");
    }

    form.addEventListener("change", (event) => {
      if (event.target.name === "rules") buildList();
      if (event.target.name === "opponent") select();
      updateDetails();
    });
    buildList();
    updateDetails();
    return {
      get ruleset() { return rules.value; },
      get kind() { return resolveKind(opponent().value, rules.value, level.value, expertAvailable); },
      restore(config) {
        rules.value = config.ruleset;
        const deep = config.kind === "deepTurnSearch";
        selected[config.ruleset] = deep ? "rank5Derived" : config.kind;
        if (deep || config.kind === "rank5Derived") level.value = deep ? "expert" : "fast";
        buildList();
        updateDetails();
      },
    };
  }

  function setupReplaySelect(select, level, expertAvailable) {
    for (const key of presets.standard) select.add(new Option(players[key].label, key));
    if (expertAvailable) level.add(new Option("Expert · 400k", "expert"));
    return () => resolveKind(select.value, "standard", level.value, expertAvailable);
  }

  // Digits run clockwise from north. The order of edges matters for the book.
  function relayRequest(snapshot) {
    const side = snapshot.humanPlayer === "one" ? 1 : 0;
    const directions = [7, 0, 1, 6, null, 2, 5, 4, 3];
    let history = "";
    let firstTurn = true;
    for (const move of snapshot.replay.moves) {
      const dx = move.to.x - move.from.x;
      const dy = move.to.y - move.from.y;
      const d = directions[(dy + 1) * 3 + dx + 1];
      if (Math.abs(dx) > 1 || Math.abs(dy) > 1 || d == null) {
        throw new Error("Invalid move in the game history.");
      }
      history += d;
      if (move.player !== snapshot.humanPlayer) firstTurn = false;
    }
    return { sessionId: snapshot.sessionId, revision: snapshot.revision, side, history, firstTurn };
  }

  root.PaperSoccerOpponents = Object.freeze({
    displayName, resolveKind, createPicker, setupReplaySelect, relayRequest,
  });
}(globalThis));
