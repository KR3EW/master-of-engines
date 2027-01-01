"use strict";
// Makes the finished page move: the dial, the race, the repairs, the feel of a speed, the experts, copying commands. No network, no storage.
(function () {
  var box = document.getElementById("page-data");
  if (!box) { return; }
  var data = JSON.parse(box.textContent);
  var still = window.matchMedia("(prefers-reduced-motion: reduce)");
  var svgNS = "http://www.w3.org/2000/svg";

  function make(tag, name, text) {
    var node = document.createElement(tag);
    if (name) { node.className = name; }
    if (text !== undefined) { node.textContent = text; }
    return node;
  }
  function shape(tag, attributes) {
    var node = document.createElementNS(svgNS, tag);
    Object.keys(attributes).forEach(function (key) { node.setAttribute(key, attributes[key]); });
    return node;
  }
  // A row of buttons of which one is pressed.
  function choice(label, names, chosen) {
    var group = make("div", "choice-row");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", label);
    var buttons = names.map(function (name, index) {
      var button = make("button", "", name);
      button.type = "button";
      button.addEventListener("click", function () { press(index); chosen(index); });
      group.appendChild(button);
      return button;
    });
    function press(index) {
      buttons.forEach(function (button, at) { button.setAttribute("aria-pressed", String(at === index)); });
    }
    press(0);
    group.press = press;
    return group;
  }

  // ---- The dial: how much of our calculated gain arrives. Everything that shows MoE listens to it. ----
  var share = 100, listeners = [];
  // As in the tables: whole numbers, from 1,000 on whole tens. story.py rounds the same way.
  function rounded(value) {
    var step = value >= 1000 ? 10 : 1;
    return (Math.floor(value / step + 0.5) * step).toLocaleString("en-US");
  }
  // Our own engine with serve.sh in one row at the present share. At both ends it is the cell of the table, letter by letter.
  // What was never measured has no start, so the dial does not move it.
  function ours(row) {
    var own = data.own[row];
    if (own.base === null) { return { text: own.text }; }
    function at(end) { return own.base + (end - own.base) * share / 100; }
    return { low: at(own.low), high: at(own.high), text: share === 100 ? own.text : share === 0 ? own.baseText : rounded(at(own.high)), expected: own.expected };
  }
  function dial() {
    var box = make("div", "dial"), top = make("div", "dial-top"), label = make("label", "", "How much of our calculated gain arrives?");
    var value = make("output", "dial-value"), input = make("input"), rail = make("div", "rail"), mark = make("span", "median");
    var says = make("p", "dial-says"), stops = make("div", "choice-row stops"), buttons = [];
    input.type = "range";
    input.min = "0";
    input.max = "100";
    input.step = "1";
    input.id = "dial";
    input.value = String(share);
    label.htmlFor = value.htmlFor = "dial";
    mark.setAttribute("aria-hidden", "true");
    mark.textContent = data.median + " %";
    rail.style.setProperty("--median", data.median / 100);
    [[0, "0 %: as measured in December"], [data.median, data.median + " %: median of " + data.count + " earlier calculations"],
      [100, "100 %: calculated in full"]].forEach(function (stop) {
      var button = make("button", "", stop[1]);
      button.type = "button";
      button.addEventListener("click", function () { turn(stop[0]); });
      buttons.push([stop[0], button]);
      stops.appendChild(button);
    });
    [label, value].forEach(function (node) { top.appendChild(node); });
    [input, mark].forEach(function (node) { rail.appendChild(node); });
    [top, rail, stops, says].forEach(function (node) { box.appendChild(node); });
    input.addEventListener("input", function () { turn(Number(input.value)); });
    function turn(to) {
      share = to;
      input.value = String(to);
      listeners.forEach(function (listener) { listener(); });
    }
    // now: what the task shown says about it
    box.tell = function (now, off) {
      value.textContent = share + " %";
      rail.style.setProperty("--share", share / 100);
      input.disabled = off;
      buttons.forEach(function (pair) { pair[1].disabled = off; pair[1].setAttribute("aria-pressed", String(pair[0] === share)); });
      input.setAttribute("aria-valuetext", share + " percent. MoE " + data.version + ": " + now.text + " tokens per second, " +
        (share === 0 ? "as measured with 0.1.2" : "calculated"));
      says.textContent = off ? (now.text ? "These lanes are measured." : "Nothing is calculated here.") + " The dial moves only calculated values."
        : share === 0 ? "Nothing arrives: MoE " + data.version + " is as fast as the 0.1.2 we measured on December 23."
          : (share === 100 ? "All of it arrives, calculated: " : share + " % of it arrives, calculated: ") + "MoE " + data.version + " with serve.sh at " + now.text +
            " tokens per second." + (now.expected ? " Expected with serve.sh: " + now.expected + "." : "") +
            " The dial moves only MoE, not the others.";
      box.classList.toggle("off", off);
    };
    return box;
  }

  // ---- The race ----
  function race(root) {
    var task = 0, later = true, whole = false, running = 0;
    var knob = dial();
    var tasks = choice("Task", data.races.map(function (r) { return r.task; }), function (index) {
      task = index;
      // Nobody has reported this task for the newer versions: show what was measured.
      if (later && data.races[task].newer.length === 0) { later = false; times.press(1); }
      if (!data.races[task].round) { whole = false; counts.press(0); }
      show();
    });
    var times = choice("Versions", ["Newest versions, calculated", "Measured on December 23"], function (index) {
      later = index === 0;
      if (later) { whole = false; counts.press(0); }
      show();
    });
    // Crucible holds its first words back. Over the whole round that is no advantage, and only the measurement knows whole rounds.
    var counts = choice("What is counted", ["From the first word", "Whole round"], function (index) {
      whole = index === 1;
      if (whole) { later = false; times.press(1); }
      show();
    });
    var start = make("button", "go", "Start the race");
    start.type = "button";
    var note = make("p", "race-note"), result = make("p", "race-result"), list = make("ol", "lanes");
    result.setAttribute("role", "status");
    var bar = make("div", "race-bar"), left = make("div", "race-choices");
    left.appendChild(times);
    left.appendChild(counts);
    bar.appendChild(left);
    bar.appendChild(start);
    root.textContent = "";
    [knob, tasks, bar, note, list, result].forEach(function (node) { root.appendChild(node); });
    var lanes = [];

    // MoE runs with serve.sh, which is the upper end of its range; the others in the middle of theirs.
    function pace(lane) { return lane.own ? lane.high : (lane.low + lane.high) / 2; }
    function work() { return whole ? data.races[task].roundWork : data.races[task].work; }
    function unit() { return data.races[task].unit + (whole ? ", from sending the requests" : ""); }
    function idle() {
      running += 1;
      start.textContent = "Start the race";
      result.textContent = "";
    }
    function show() {
      idle();
      var now = data.races[task], from = whole ? now.round : later ? now.newer : now.measured;
      counts.hidden = !now.round;
      start.disabled = from.length === 0;
      list.textContent = "";
      list.className = later ? "lanes calculated" : "lanes";
      note.textContent = from.length === 0 ? now.row + ": nobody has reported it for the newer versions. Press Measured."
        : whole ? "Whole round, from sending the requests to the last token: measured on December 23, 2026, with the versions of then. Tokens per second. Not in this race: MoE " +
          data.version + ", calculated " + data.rounds[now.row].range + ", expected " + data.rounds[now.row].expected + "."
          : now.row + (later ? ": newest versions, calculated and not measured. " : ": measured on December 23, 2026. ") + "Tokens per second.";
      // The scale does not move with the dial.
      var longest = Math.max.apply(null, from.map(pace).concat([1]));
      // What is measured goes by speed. What is calculated keeps the order of the table: it is no ranking.
      var order = later ? from.slice() : from.slice().sort(function (a, b) { return pace(b) - pace(a); });
      lanes = order.map(function (lane) {
        var item = make("li", lane.own ? "own" : ""), who = make("span", "who", lane.name);
        if (lane.mark) { who.appendChild(document.createTextNode(" ")); who.appendChild(make("i", "", lane.mark)); }
        var track = shape("svg", { "class": "track", "aria-hidden": "true", focusable: "false" });
        var full = (100 * pace(lane) / longest).toFixed(2) + "%";
        if (lane.own && later) { track.appendChild(shape("rect", { "class": "full", height: "100%", width: full })); }
        var fill = shape("rect", { "class": "fill", height: "100%", width: full });
        track.appendChild(fill);
        if (lane.own && later) {
          track.appendChild(shape("rect", { "class": "was", height: "100%", width: (100 * data.own[now.row].base / longest).toFixed(2) + "%" }));
        }
        var rate = make("span", "rate");
        [who, track, rate].forEach(function (node) { item.appendChild(node); });
        list.appendChild(item);
        return { low: lane.low, high: lane.high, text: lane.text, about: lane.about, limit: lane.limit, own: lane.own, ranked: !lane.mark, name: lane.name,
          longest: longest, fill: fill, rate: rate, item: item, done: false };
      });
      settle();
    }
    // Puts every lane to its speed; called by the dial too, which does not touch the others.
    function settle() {
      var row = data.races[task].row;
      list.classList.remove("running");
      lanes.forEach(function (lane) {
        if (lane.own && later) {
          var now = ours(row);
          lane.low = now.low;
          lane.high = now.high;
          lane.text = now.text;
          lane.about = share > 0;
        }
        lane.speed = pace(lane);
        lane.done = false;
        lane.item.classList.remove("first");
        lane.fill.setAttribute("width", (100 * lane.speed / lane.longest).toFixed(2) + "%");
        lane.rate.textContent = (lane.about && !lane.limit ? "≈ " : "") + lane.text;
      });
      var mine = lanes.length && data.own[row] ? ours(row) : { text: "" };
      knob.tell(mine, !later || lanes.length === 0);
    }
    listeners.push(function () { if (later) { idle(); settle(); } });

    // Whoever is ranked and not clearly behind the fastest. Ranges that overlap, or less than 3 % between them, are a tie.
    // A lower limit says nothing about how fast it really is, so it is never clearly behind.
    function front() {
      var ranked = lanes.filter(function (lane) { return lane.ranked; });
      var fastest = ranked.reduce(function (one, other) { return other.speed > one.speed ? other : one; });
      return ranked.filter(function (lane) { return lane === fastest || lane.limit || lane.high * 1.03 >= fastest.low; })
        .sort(function (a, b) { return a.own - b.own || b.speed - a.speed; });
    }
    function seconds(lane) { return (work() / lane.speed).toFixed(1) + " s"; }
    function tell() {
      var close = front(), own = lanes.filter(function (lane) { return lane.own; });
      var names = close.map(function (lane) { return lane.name + " " + (lane.limit ? "at most " : "") + seconds(lane); });
      var text = close.length > 1 ? "Too close to call between " + names.slice(0, -1).join(", ") + " and " + names[names.length - 1]
        : close[0].name + " needs " + seconds(close[0]);
      text += " for " + work().toLocaleString("en-US") + " " + unit() + ".";
      own.forEach(function (lane) { if (close.indexOf(lane) < 0) { text += " " + lane.name + ": " + seconds(lane) + "."; } });
      result.textContent = text + (later ? " Calculated, not measured" + (share < 100 ? ", with " + share + " % of our gain." : ".") : "");
    }
    function run() {
      settle();
      var mine = running += 1, begin = null, places = 0, close = front(), first = !later && close.length === 1 ? close[0] : null;
      start.textContent = "Start again";
      result.textContent = "";
      list.classList.add("running");
      function arrive(lane) {
        lane.done = true;
        places += 1;
        lane.fill.setAttribute("width", "100%");
        lane.rate.textContent = seconds(lane);
        if (lane === first) { lane.item.classList.add("first"); }
      }
      if (still.matches) { lanes.forEach(arrive); tell(); return; }
      function step(time) {
        if (mine !== running) { return; }
        if (begin === null) { begin = time; }
        lanes.forEach(function (lane) {
          if (lane.done) { return; }
          var part = (time - begin) / 1000 * lane.speed / work();
          if (part >= 1) { arrive(lane); return; }
          lane.fill.setAttribute("width", (100 * part).toFixed(2) + "%");
          lane.rate.textContent = Math.floor(part * work()).toLocaleString("en-US");
        });
        if (places < lanes.length) { window.requestAnimationFrame(step); } else { tell(); }
      }
      window.requestAnimationFrame(step);
    }
    start.addEventListener("click", run);
    show();
  }

  // ---- The charts of all tasks follow the dial ----
  function charts(box) {
    var items = Array.prototype.slice.call(box.querySelectorAll(".moves .own")), echo = document.getElementById("dial-echo");
    var head = document.getElementById("steps-share"), cells = Array.prototype.slice.call(box.querySelectorAll("#steps tbody tr"));
    listeners.push(function () {
      items.forEach(function (item, index) {
        var row = data.charts[index], own = data.own[row], now = ours(row), scale = Number(item.getAttribute("data-scale"));
        function at(value) { return (100 * value / scale).toFixed(2) + "%"; }
        var ring = item.querySelector(".ring"), way = item.querySelector(".way"), reach = item.querySelector(".reach");
        ring.setAttribute("cx", at(now.high));
        way.setAttribute("x2", at(now.high));
        if (reach) { reach.setAttribute("x1", at(now.low)); reach.setAttribute("x2", at(now.high)); }
        item.querySelector(".rate").textContent = share === 0 ? own.baseText + ", nothing arrives" : own.baseText + " → " + now.text;
      });
      if (head) { head.textContent = share + " %"; }
      cells.forEach(function (row) { row.cells[2].textContent = ours(row.cells[0].textContent).text; });
      echo.textContent = "The rings of MoE and the table stand at " + share + " % of the calculated gain. ";
      var back = make("a", "", "Turn the dial");
      back.href = "#race";
      echo.appendChild(back);
    });
    listeners[listeners.length - 1]();
  }

  // ---- Which of the repaired faults could have hit me? ----
  function repairs(root) {
    var items = Array.prototype.slice.call(document.querySelectorAll(".faults li")), chosen = {};
    var group = make("div", "choice-row"), says = make("p", "race-note");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", "What do you use?");
    says.setAttribute("role", "status");
    data.concerns.forEach(function (name, index) {
      var button = make("button", "", name);
      button.type = "button";
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", function () {
        chosen[index] = !chosen[index];
        button.setAttribute("aria-pressed", String(chosen[index]));
        mark();
      });
      group.appendChild(button);
    });
    function mark() {
      var any = Object.keys(chosen).some(function (key) { return chosen[key]; }), hits = 0;
      items.forEach(function (item) {
        var hit = item.getAttribute("data-who").split(" ").some(function (who) { return who === "-1" || chosen[who]; });
        if (hit) { hits += 1; }
        item.classList.toggle("aside", any && !hit);
      });
      says.textContent = any ? hits + " of " + items.length + " could have hit you. Those that concern everybody are counted in." : "Press what you use, and see what could have hit you.";
    }
    root.appendChild(group);
    root.appendChild(says);
    mark();
  }

  // ---- The feel of a speed ----
  function feel(root) {
    var kind = 0, rate = 0, running = 0;
    var kinds = choice("Text", data.feel.map(function (f) { return f.name; }), function (index) { kind = index; rate = 0; rates(); write(); });
    var speeds = make("div", "speeds"), sheet = make("div", "sheet"), text = make("p", "typed"), meter = make("p", "meter");
    var number = make("strong"), unit = make("span", "", "tokens per second, calculated"), again = make("button", "", "Write it again");
    again.type = "button";
    [number, unit, again].forEach(function (node) { meter.appendChild(node); });
    sheet.appendChild(text);
    root.textContent = "";
    [kinds, speeds, sheet, meter].forEach(function (node) { root.appendChild(node); });
    text.setAttribute("aria-live", "off");

    function rates() {
      speeds.textContent = "";
      speeds.appendChild(choice("Settings", data.feel[kind].rates.map(function (r) { return r.label; }), function (index) { rate = index; write(); }));
    }
    function write() {
      var mine = running += 1, now = data.feel[kind], speed = now.rates[rate], begin = null;
      var letters = (speed.low + speed.high) / 2 * now.size;
      number.textContent = speed.text;
      sheet.className = now.code ? "sheet code" : "sheet";
      if (still.matches) { text.textContent = now.sample; return; }
      text.textContent = "";
      function step(time) {
        if (mine !== running) { return; }
        if (begin === null) { begin = time; }
        var tokens = Math.floor((time - begin) / 1000 * letters / now.size);
        var shown = Math.min(now.sample.length, Math.round(tokens * now.size));
        text.textContent = now.sample.slice(0, shown);
        if (shown < now.sample.length) { window.requestAnimationFrame(step); }
      }
      window.requestAnimationFrame(step);
    }
    again.addEventListener("click", write);
    rates();
    text.textContent = data.feel[0].sample;
    number.textContent = data.feel[0].rates[0].text;
    if (data.feel[0].code) { sheet.className = "sheet code"; }
    if ("IntersectionObserver" in window && !still.matches) {
      var once = new IntersectionObserver(function (entries) {
        if (entries.some(function (entry) { return entry.isIntersecting; })) { once.disconnect(); write(); }
      }, { threshold: 0.6 });
      once.observe(sheet);
    }
  }

  // ---- The experts: one press, one token ----
  function experts(figure) {
    var picture = figure.querySelector("svg"), hold = figure.querySelector(".hold");
    var words = "The harbour wakes before the town does and nobody hurries".split(" ");
    var at = -1, lit = shape("g", { "class": "lit" });
    var line = make("p", "sentence"), next = make("button", "", "Next token");
    next.type = "button";
    var spans = words.map(function (word) {
      var span = make("span", "", word);
      line.appendChild(span);
      line.appendChild(document.createTextNode(" "));
      return span;
    });
    function press() {
      hold.open = true;
      figure.classList.add("manual");
      at = (at + 1) % words.length;
      spans.forEach(function (span, index) { span.className = index < at ? "past" : index === at ? "now" : ""; });
      if (!lit.parentNode) { picture.appendChild(lit); }
      lit.textContent = "";
      var taken = {};
      while (Object.keys(taken).length < 10) { taken[Math.floor(Math.random() * 512)] = true; }
      Object.keys(taken).forEach(function (cell) {
        lit.appendChild(shape("rect", { x: (cell % 32) * 10, y: Math.floor(cell / 32) * 10, width: 7.8, height: 7.8, rx: 1.7 }));
      });
    }
    next.addEventListener("click", press);
    hold.addEventListener("toggle", function () { if (!hold.open) { figure.classList.remove("manual"); } });
    var row = make("div", "play");
    row.appendChild(next);
    row.appendChild(line);
    figure.appendChild(row);
  }

  // ---- Copy a command ----
  function copies() {
    if (!navigator.clipboard) { return; }
    document.querySelectorAll(".command").forEach(function (command) {
      var button = make("button", "copy", "Copy");
      button.type = "button";
      button.addEventListener("click", function () {
        navigator.clipboard.writeText(command.querySelector("code").textContent).then(function () {
          button.textContent = "Copied";
          window.setTimeout(function () { button.textContent = "Copy"; }, 1600);
        }, function () { button.textContent = "Select it"; });
      });
      command.appendChild(button);
    });
  }

  // ---- A link into a folded part opens it ----
  function unfold() {
    var target = window.location.hash.length > 1 && document.getElementById(window.location.hash.slice(1));
    var fold = target && target.closest("details.more");
    // A heading whose numbers are folded below it opens them too.
    fold = fold || (target && (target.matches("section") ? target : target.parentNode).querySelector(":scope > details.more"));
    if (fold && !fold.open) { fold.open = true; target.scrollIntoView(); }
  }
  window.addEventListener("hashchange", unfold);
  unfold();

  document.documentElement.classList.add("js");
  var raceRoot = document.getElementById("race-app"), feelRoot = document.getElementById("feel-app"), grid = document.querySelector(".experts");
  if (raceRoot) { race(raceRoot); }
  var newer = document.querySelector(".newer"), repairsRoot = document.getElementById("repairs-app");
  if (newer) { charts(newer); }
  if (repairsRoot) { repairs(repairsRoot); }
  if (feelRoot && data.feel.length) { feel(feelRoot); }
  if (grid) { experts(grid); }
  copies();
}());
