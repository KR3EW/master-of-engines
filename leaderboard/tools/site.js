"use strict";
// Makes the finished page move: the race, the feel of a speed, the experts, copying commands. No network, no storage.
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

  // ---- The race ----
  function race(root) {
    var task = 0, later = true, running = 0;
    var tasks = choice("Task", data.races.map(function (r) { return r.task; }), function (index) { task = index; show(); });
    var times = choice("Versions", ["Newest versions, calculated", "Measured on December 23"], function (index) { later = index === 0; show(); });
    var start = make("button", "go", "Start the race");
    start.type = "button";
    var note = make("p", "race-note"), result = make("p", "race-result"), list = make("ol", "lanes");
    result.setAttribute("role", "status");
    var bar = make("div", "race-bar");
    bar.appendChild(times);
    bar.appendChild(start);
    root.textContent = "";
    [tasks, bar, note, list, result].forEach(function (node) { root.appendChild(node); });
    var lanes = [];

    function middle(lane) { return (lane.low + lane.high) / 2; }
    function show() {
      running += 1;
      var now = data.races[task], from = later ? now.newer : now.measured;
      start.disabled = from.length === 0;
      start.textContent = "Start the race";
      result.textContent = "";
      list.textContent = "";
      list.className = later ? "lanes calculated" : "lanes";
      note.textContent = from.length === 0 ? now.row + ": nobody has published enough to calculate this one."
        : now.row + (later ? ": newest versions, calculated and not measured. " : ": measured on December 23, 2026. ") + "Tokens per second.";
      var longest = Math.max.apply(null, from.map(middle).concat([1]));
      lanes = from.slice().sort(function (a, b) { return middle(b) - middle(a); }).map(function (lane) {
        var item = make("li", lane.own ? "own" : ""), who = make("span", "who", lane.name);
        if (lane.mark) { who.appendChild(document.createTextNode(" ")); who.appendChild(make("i", "", lane.mark)); }
        var track = shape("svg", { "class": "track", "aria-hidden": "true", focusable: "false" });
        var fill = shape("rect", { "class": "fill", height: "100%", width: (100 * middle(lane) / longest).toFixed(2) + "%" });
        track.appendChild(fill);
        var rate = make("span", "rate", (lane.about && lane.text.indexOf("up to") < 0 ? "≈ " : "") + lane.text);
        [who, track, rate].forEach(function (node) { item.appendChild(node); });
        list.appendChild(item);
        return { speed: middle(lane), low: lane.low, high: lane.high, ranked: !lane.mark, name: lane.name, fill: fill, rate: rate, item: item, done: false };
      });
    }
    function run() {
      var mine = running += 1, now = data.races[task], begin = null, places = 0;
      start.textContent = "Start again";
      result.textContent = "";
      lanes.forEach(function (lane) { lane.done = false; lane.item.classList.remove("first"); });
      if (still.matches) { finish(); return; }
      function finish() {
        lanes.forEach(function (lane) {
          lane.fill.setAttribute("width", "100%");
          lane.rate.textContent = (now.work / lane.speed).toFixed(1) + " s";
          lane.item.classList.toggle("first", lane === best());
        });
        tell();
      }
      // The first two of those that are ranked. Ranges that overlap, or less than 3 % between them, are a tie: then nobody is first.
      function front() { return lanes.filter(function (lane) { return lane.ranked; }).slice(0, 2); }
      function best() { var two = front(); return two.length > 1 && two[1].high * 1.03 >= two[0].low ? null : two[0]; }
      function time(lane) { return lane.name + " " + (now.work / lane.speed).toFixed(1) + " s"; }
      function tell() {
        if (!best()) {
          var close = front(), mine = lanes.filter(function (lane) { return lane.item.classList.contains("own") && close.indexOf(lane) < 0; });
          // Only the two in front are close. Whoever comes behind them has a sentence of its own.
          result.textContent = "Too close to call between " + close.map(time).join(" and ") + " for " + now.work.toLocaleString("en-US") + " " +
            now.unit + "." + mine.map(function (lane) { return " " + time(lane) + "."; }).join("") + (later ? " Calculated, not measured." : "");
          return;
        }
        var first = best(), own = lanes.filter(function (lane) { return lane.item.classList.contains("own"); })[0];
        var text = first.name + " needs " + (now.work / first.speed).toFixed(1) + " s for " + now.work.toLocaleString("en-US") + " " + now.unit;
        if (own && own !== first) { text += ", " + own.name + " " + (now.work / own.speed).toFixed(1) + " s"; }
        result.textContent = text + (later ? ". Calculated, not measured." : ".");
      }
      function step(time) {
        if (mine !== running) { return; }
        if (begin === null) { begin = time; }
        var seconds = (time - begin) / 1000;
        lanes.forEach(function (lane) {
          if (lane.done) { return; }
          var part = Math.min(1, seconds * lane.speed / now.work);
          lane.fill.setAttribute("width", (100 * part).toFixed(2) + "%");
          if (part === 1) {
            lane.done = true;
            places += 1;
            lane.rate.textContent = (now.work / lane.speed).toFixed(1) + " s";
            if (lane === best()) { lane.item.classList.add("first"); }
          } else {
            lane.rate.textContent = Math.floor(part * now.work).toLocaleString("en-US");
          }
        });
        if (places < lanes.length) { window.requestAnimationFrame(step); } else { tell(); }
      }
      window.requestAnimationFrame(step);
    }
    start.addEventListener("click", run);
    show();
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
    if (fold && !fold.open) { fold.open = true; target.scrollIntoView(); }
  }
  window.addEventListener("hashchange", unfold);
  unfold();

  document.documentElement.classList.add("js");
  var raceRoot = document.getElementById("race-app"), feelRoot = document.getElementById("feel-app"), grid = document.querySelector(".experts");
  if (raceRoot) { race(raceRoot); }
  if (feelRoot && data.feel.length) { feel(feelRoot); }
  if (grid) { experts(grid); }
  copies();
}());
