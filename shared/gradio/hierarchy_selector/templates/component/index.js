const {
  SvelteComponent: Tl,
  append: A,
  attr: y,
  check_outros: Ut,
  create_component: Rl,
  destroy_block: Zl,
  destroy_component: jl,
  detach: he,
  element: ve,
  empty: Xt,
  ensure_array_like: We,
  flush: x,
  group_outros: Yt,
  init: ql,
  insert: fe,
  listen: He,
  mount_component: Ol,
  noop: Gl,
  outro_and_destroy_block: Kl,
  run_all: at,
  safe_not_equal: Ql,
  set_data: $t,
  set_style: xe,
  space: ce,
  stop_propagation: St,
  svg_element: ae,
  text: xt,
  toggle_class: T,
  transition_in: Ze,
  transition_out: et,
  update_keyed_each: Ft
} = window.__gradio__svelte__internal;
function It(l, e, t) {
  const n = l.slice();
  n[20] = e[t];
  const r = (
    /*checkedLeaves*/
    n[6] ? (
      /*checkedLeaves*/
      n[6].has(
        /*valueForItem*/
        n[12](
          /*item*/
          n[20]
        )
      )
    ) : (
      /*value*/
      n[4].includes(
        /*valueForItem*/
        n[12](
          /*item*/
          n[20]
        )
      )
    )
  );
  return n[21] = r, n;
}
function Mt(l, e, t) {
  var g, p;
  const n = l.slice();
  n[24] = e[t];
  const r = el(
    /*folder*/
    n[24]
  );
  n[25] = r;
  const s = (
    /*valueForFolder*/
    n[13](
      /*folder*/
      n[24]
    )
  );
  n[26] = s;
  const a = (
    /*folderStates*/
    (g = n[7]) == null ? void 0 : g[
      /*folderValue*/
      n[26]
    ]
  );
  n[27] = a;
  const c = (
    /*state*/
    n[27] ? (
      /*state*/
      n[27].all
    ) : (
      /*folderValue*/
      n[26] !== "" && /*value*/
      n[4].includes(
        /*folderValue*/
        n[26]
      )
    )
  );
  n[21] = c;
  const o = (
    /*state*/
    (p = n[27]) == null ? void 0 : p.partial
  );
  return n[28] = o, n;
}
function Wl(l) {
  let e, t, n, r, s, a, c, o, g, p;
  function _() {
    return (
      /*click_handler*/
      l[15](
        /*folder*/
        l[24]
      )
    );
  }
  return {
    c() {
      e = ve("button"), t = ae("svg"), n = ae("path"), y(n, "d", r = /*partial*/
      l[28] ? "M3.5 8h9" : "M3.5 8.3l3 3 6-6.6"), y(t, "viewBox", "0 0 16 16"), y(t, "aria-hidden", "true"), y(e, "type", "button"), y(e, "class", "hierarchy-check"), y(e, "aria-pressed", s = /*partial*/
      l[28] ? "mixed" : (
        /*selected*/
        l[21]
      )), y(e, "aria-disabled", a = /*covered*/
      l[5] && !/*selected*/
      l[21]), y(e, "aria-label", c = `Select all of ${pe(
        /*folder*/
        l[24]
      )}`), y(e, "title", o = /*covered*/
      l[5] && !/*selected*/
      l[21] ? "Included by a selected folder" : `Select all of ${pe(
        /*folder*/
        l[24]
      )}`), T(
        e,
        "hierarchy-check-on",
        /*selected*/
        l[21]
      ), T(
        e,
        "hierarchy-check-partial",
        /*partial*/
        l[28]
      ), T(
        e,
        "hierarchy-check-covered",
        /*covered*/
        l[5] && !/*selected*/
        l[21]
      );
    },
    m(u, f) {
      fe(u, e, f), A(e, t), A(t, n), g || (p = [
        He(e, "click", St(_)),
        He(e, "keydown", St(Xl))
      ], g = !0);
    },
    p(u, f) {
      l = u, f & /*folderStates, valueForFolder, folders*/
      8321 && r !== (r = /*partial*/
      l[28] ? "M3.5 8h9" : "M3.5 8.3l3 3 6-6.6") && y(n, "d", r), f & /*folderStates, valueForFolder, folders, value*/
      8337 && s !== (s = /*partial*/
      l[28] ? "mixed" : (
        /*selected*/
        l[21]
      )) && y(e, "aria-pressed", s), f & /*covered, folderStates, valueForFolder, folders, value*/
      8369 && a !== (a = /*covered*/
      l[5] && !/*selected*/
      l[21]) && y(e, "aria-disabled", a), f & /*folders*/
      1 && c !== (c = `Select all of ${pe(
        /*folder*/
        l[24]
      )}`) && y(e, "aria-label", c), f & /*covered, folderStates, valueForFolder, folders, value*/
      8369 && o !== (o = /*covered*/
      l[5] && !/*selected*/
      l[21] ? "Included by a selected folder" : `Select all of ${pe(
        /*folder*/
        l[24]
      )}`) && y(e, "title", o), f & /*folderStates, valueForFolder, folders, value*/
      8337 && T(
        e,
        "hierarchy-check-on",
        /*selected*/
        l[21]
      ), f & /*folderStates, valueForFolder, folders*/
      8321 && T(
        e,
        "hierarchy-check-partial",
        /*partial*/
        l[28]
      ), f & /*covered, folderStates, valueForFolder, folders, value*/
      8369 && T(
        e,
        "hierarchy-check-covered",
        /*covered*/
        l[5] && !/*selected*/
        l[21]
      );
    },
    d(u) {
      u && he(e), g = !1, at(p);
    }
  };
}
function Jl(l) {
  let e;
  return {
    c() {
      e = ve("span");
    },
    m(t, n) {
      fe(t, e, n);
    },
    p: Gl,
    d(t) {
      t && he(e);
    }
  };
}
function Lt(l) {
  let e, t;
  return e = new tl({
    props: {
      folders: (
        /*folder*/
        l[24].folders || []
      ),
      items: (
        /*folder*/
        l[24].items || []
      ),
      depth: (
        /*depth*/
        l[2] + 1
      ),
      expanded: (
        /*expanded*/
        l[3]
      ),
      value: (
        /*value*/
        l[4]
      ),
      checkedLeaves: (
        /*checkedLeaves*/
        l[6]
      ),
      folderStates: (
        /*folderStates*/
        l[7]
      ),
      covered: (
        /*checkedLeaves*/
        l[6] ? !1 : (
          /*covered*/
          l[5] || /*selected*/
          l[21]
        )
      ),
      checkboxes: (
        /*checkboxes*/
        l[8]
      ),
      toggleItem: (
        /*toggleItem*/
        l[9]
      ),
      toggleFolder: (
        /*toggleFolder*/
        l[10]
      ),
      toggleFolderSelection: (
        /*toggleFolderSelection*/
        l[11]
      ),
      valueForItem: (
        /*valueForItem*/
        l[12]
      ),
      valueForFolder: (
        /*valueForFolder*/
        l[13]
      ),
      labelForItem: (
        /*labelForItem*/
        l[14]
      )
    }
  }), {
    c() {
      Rl(e.$$.fragment);
    },
    m(n, r) {
      Ol(e, n, r), t = !0;
    },
    p(n, r) {
      const s = {};
      r & /*folders*/
      1 && (s.folders = /*folder*/
      n[24].folders || []), r & /*folders*/
      1 && (s.items = /*folder*/
      n[24].items || []), r & /*depth*/
      4 && (s.depth = /*depth*/
      n[2] + 1), r & /*expanded*/
      8 && (s.expanded = /*expanded*/
      n[3]), r & /*value*/
      16 && (s.value = /*value*/
      n[4]), r & /*checkedLeaves*/
      64 && (s.checkedLeaves = /*checkedLeaves*/
      n[6]), r & /*folderStates*/
      128 && (s.folderStates = /*folderStates*/
      n[7]), r & /*checkedLeaves, covered, folderStates, valueForFolder, folders, value*/
      8433 && (s.covered = /*checkedLeaves*/
      n[6] ? !1 : (
        /*covered*/
        n[5] || /*selected*/
        n[21]
      )), r & /*checkboxes*/
      256 && (s.checkboxes = /*checkboxes*/
      n[8]), r & /*toggleItem*/
      512 && (s.toggleItem = /*toggleItem*/
      n[9]), r & /*toggleFolder*/
      1024 && (s.toggleFolder = /*toggleFolder*/
      n[10]), r & /*toggleFolderSelection*/
      2048 && (s.toggleFolderSelection = /*toggleFolderSelection*/
      n[11]), r & /*valueForItem*/
      4096 && (s.valueForItem = /*valueForItem*/
      n[12]), r & /*valueForFolder*/
      8192 && (s.valueForFolder = /*valueForFolder*/
      n[13]), r & /*labelForItem*/
      16384 && (s.labelForItem = /*labelForItem*/
      n[14]), e.$set(s);
    },
    i(n) {
      t || (Ze(e.$$.fragment, n), t = !0);
    },
    o(n) {
      et(e.$$.fragment, n), t = !1;
    },
    d(n) {
      jl(e, n);
    }
  };
}
function Bt(l, e) {
  let t, n, r, s, a, c, o, g, p, _, u = pe(
    /*folder*/
    e[24]
  ) + "", f, v, E, M = (
    /*expanded*/
    e[3].has(
      /*path*/
      e[25]
    )
  ), D, I, L, X;
  function q(V, B) {
    if (
      /*checkboxes*/
      V[8] && /*folderValue*/
      V[26] === ""
    ) return Jl;
    if (
      /*checkboxes*/
      V[8]
    ) return Wl;
  }
  let b = q(e), h = b && b(e);
  function G() {
    return (
      /*click_handler_1*/
      e[16](
        /*path*/
        e[25]
      )
    );
  }
  function N(...V) {
    return (
      /*keydown_handler_1*/
      e[17](
        /*path*/
        e[25],
        ...V
      )
    );
  }
  let S = M && Lt(e);
  return {
    key: l,
    first: null,
    c() {
      t = ve("div"), n = ae("svg"), r = ae("path"), s = ce(), h && h.c(), a = ce(), c = ae("svg"), o = ae("path"), g = ae("path"), p = ce(), _ = ve("span"), f = xt(u), E = ce(), S && S.c(), D = Xt(), y(r, "d", "M6 4.5L10 8l-4 3.5"), y(n, "class", "hierarchy-twist svelte-t2420k"), y(n, "viewBox", "0 0 16 16"), y(n, "aria-hidden", "true"), T(
        n,
        "hierarchy-twist-open",
        /*expanded*/
        e[3].has(
          /*path*/
          e[25]
        )
      ), y(o, "d", "M2.75 6.25h5.4l1.55 1.7h7.55c.55 0 1 .45 1 1v6.3c0 .55-.45 1-1 1H2.75c-.55 0-1-.45-1-1v-8c0-.55.45-1 1-1Z"), y(g, "d", "M2.25 7.95V5.6c0-.55.45-1 1-1h4.5l1.35 1.65"), y(c, "class", "hierarchy-icon hierarchy-folder-icon svelte-t2420k"), y(c, "viewBox", "0 0 20 20"), y(c, "aria-hidden", "true"), y(_, "class", "hierarchy-name svelte-t2420k"), y(t, "class", "hierarchy-row hierarchy-folder svelte-t2420k"), y(t, "role", "button"), y(t, "tabindex", "0"), y(t, "title", v = pe(
        /*folder*/
        e[24]
      )), T(
        t,
        "hierarchy-row-check",
        /*checkboxes*/
        e[8]
      ), T(
        t,
        "hierarchy-folder-selected",
        /*selected*/
        e[21]
      ), xe(t, "padding-left", `${/*depth*/
      e[2] * 18 + 6}px`), this.first = t;
    },
    m(V, B) {
      fe(V, t, B), A(t, n), A(n, r), A(t, s), h && h.m(t, null), A(t, a), A(t, c), A(c, o), A(c, g), A(t, p), A(t, _), A(_, f), fe(V, E, B), S && S.m(V, B), fe(V, D, B), I = !0, L || (X = [
        He(t, "click", G),
        He(t, "keydown", N)
      ], L = !0);
    },
    p(V, B) {
      e = V, (!I || B & /*expanded, folderPath, folders*/
      9) && T(
        n,
        "hierarchy-twist-open",
        /*expanded*/
        e[3].has(
          /*path*/
          e[25]
        )
      ), b === (b = q(e)) && h ? h.p(e, B) : (h && h.d(1), h = b && b(e), h && (h.c(), h.m(t, a))), (!I || B & /*folders*/
      1) && u !== (u = pe(
        /*folder*/
        e[24]
      ) + "") && $t(f, u), (!I || B & /*folders*/
      1 && v !== (v = pe(
        /*folder*/
        e[24]
      ))) && y(t, "title", v), (!I || B & /*checkboxes*/
      256) && T(
        t,
        "hierarchy-row-check",
        /*checkboxes*/
        e[8]
      ), (!I || B & /*folderStates, valueForFolder, folders, value*/
      8337) && T(
        t,
        "hierarchy-folder-selected",
        /*selected*/
        e[21]
      ), B & /*depth*/
      4 && xe(t, "padding-left", `${/*depth*/
      e[2] * 18 + 6}px`), B & /*expanded, folders*/
      9 && (M = /*expanded*/
      e[3].has(
        /*path*/
        e[25]
      )), M ? S ? (S.p(e, B), B & /*expanded, folders*/
      9 && Ze(S, 1)) : (S = Lt(e), S.c(), Ze(S, 1), S.m(D.parentNode, D)) : S && (Yt(), et(S, 1, 1, () => {
        S = null;
      }), Ut());
    },
    i(V) {
      I || (Ze(S), I = !0);
    },
    o(V) {
      et(S), I = !1;
    },
    d(V) {
      V && (he(t), he(E), he(D)), h && h.d(), S && S.d(V), L = !1, at(X);
    }
  };
}
function Vt(l) {
  let e;
  return {
    c() {
      e = ve("span"), e.innerHTML = '<svg viewBox="0 0 16 16"><path d="M3.5 8.3l3 3 6-6.6"></path></svg>', y(e, "class", "hierarchy-check"), y(e, "aria-hidden", "true"), T(
        e,
        "hierarchy-check-on",
        /*selected*/
        l[21]
      ), T(
        e,
        "hierarchy-check-covered",
        /*covered*/
        l[5] && !/*selected*/
        l[21]
      );
    },
    m(t, n) {
      fe(t, e, n);
    },
    p(t, n) {
      n & /*checkedLeaves, valueForItem, items, value*/
      4178 && T(
        e,
        "hierarchy-check-on",
        /*selected*/
        t[21]
      ), n & /*covered, checkedLeaves, valueForItem, items, value*/
      4210 && T(
        e,
        "hierarchy-check-covered",
        /*covered*/
        t[5] && !/*selected*/
        t[21]
      );
    },
    d(t) {
      t && he(e);
    }
  };
}
function Ht(l, e) {
  let t, n, r, s, a, c, o, g, p, _ = (
    /*labelForItem*/
    e[14](
      /*item*/
      e[20]
    ) + ""
  ), u, f, v, E, M, D, I = (
    /*checkboxes*/
    e[8] && Vt(e)
  );
  function L() {
    return (
      /*click_handler_2*/
      e[18](
        /*item*/
        e[20]
      )
    );
  }
  function X(...q) {
    return (
      /*keydown_handler_2*/
      e[19](
        /*item*/
        e[20],
        ...q
      )
    );
  }
  return {
    key: l,
    first: null,
    c() {
      t = ve("div"), n = ve("span"), r = ce(), I && I.c(), s = ce(), a = ae("svg"), c = ae("path"), o = ae("path"), g = ce(), p = ve("span"), u = xt(_), f = ce(), y(n, "class", "hierarchy-twist-spacer svelte-t2420k"), y(c, "d", "M5.25 2.75h6.05L15.75 7.2v10.05H5.25V2.75Z"), y(o, "d", "M11.25 2.95V7.3h4.3"), y(a, "class", "hierarchy-icon hierarchy-item-icon svelte-t2420k"), y(a, "viewBox", "0 0 20 20"), y(a, "aria-hidden", "true"), y(p, "class", "hierarchy-name svelte-t2420k"), y(t, "class", "hierarchy-row hierarchy-item svelte-t2420k"), y(t, "title", v = /*covered*/
      e[5] && !/*selected*/
      e[21] ? "Included by a selected folder" : (
        /*labelForItem*/
        e[14](
          /*item*/
          e[20]
        )
      )), y(t, "role", "button"), y(t, "tabindex", "0"), y(t, "aria-pressed", E = /*selected*/
      e[21]), T(
        t,
        "hierarchy-row-check",
        /*checkboxes*/
        e[8]
      ), T(
        t,
        "hierarchy-item-selected",
        /*selected*/
        e[21]
      ), T(
        t,
        "hierarchy-item-covered",
        /*covered*/
        e[5] && !/*selected*/
        e[21]
      ), xe(t, "padding-left", `${/*depth*/
      e[2] * 18 + 6}px`), this.first = t;
    },
    m(q, b) {
      fe(q, t, b), A(t, n), A(t, r), I && I.m(t, null), A(t, s), A(t, a), A(a, c), A(a, o), A(t, g), A(t, p), A(p, u), A(t, f), M || (D = [
        He(t, "click", L),
        He(t, "keydown", X)
      ], M = !0);
    },
    p(q, b) {
      e = q, /*checkboxes*/
      e[8] ? I ? I.p(e, b) : (I = Vt(e), I.c(), I.m(t, s)) : I && (I.d(1), I = null), b & /*labelForItem, items*/
      16386 && _ !== (_ = /*labelForItem*/
      e[14](
        /*item*/
        e[20]
      ) + "") && $t(u, _), b & /*covered, checkedLeaves, valueForItem, items, value, labelForItem*/
      20594 && v !== (v = /*covered*/
      e[5] && !/*selected*/
      e[21] ? "Included by a selected folder" : (
        /*labelForItem*/
        e[14](
          /*item*/
          e[20]
        )
      )) && y(t, "title", v), b & /*checkedLeaves, valueForItem, items, value*/
      4178 && E !== (E = /*selected*/
      e[21]) && y(t, "aria-pressed", E), b & /*checkboxes*/
      256 && T(
        t,
        "hierarchy-row-check",
        /*checkboxes*/
        e[8]
      ), b & /*checkedLeaves, valueForItem, items, value*/
      4178 && T(
        t,
        "hierarchy-item-selected",
        /*selected*/
        e[21]
      ), b & /*covered, checkedLeaves, valueForItem, items, value*/
      4210 && T(
        t,
        "hierarchy-item-covered",
        /*covered*/
        e[5] && !/*selected*/
        e[21]
      ), b & /*depth*/
      4 && xe(t, "padding-left", `${/*depth*/
      e[2] * 18 + 6}px`);
    },
    d(q) {
      q && he(t), I && I.d(), M = !1, at(D);
    }
  };
}
function Ul(l) {
  let e = [], t = /* @__PURE__ */ new Map(), n, r = [], s = /* @__PURE__ */ new Map(), a, c, o = We(
    /*folders*/
    l[0]
  );
  const g = (u) => el(
    /*folder*/
    u[24]
  );
  for (let u = 0; u < o.length; u += 1) {
    let f = Mt(l, o, u), v = g(f);
    t.set(v, e[u] = Bt(v, f));
  }
  let p = We(
    /*items*/
    l[1]
  );
  const _ = (u) => (
    /*valueForItem*/
    u[12](
      /*item*/
      u[20]
    )
  );
  for (let u = 0; u < p.length; u += 1) {
    let f = It(l, p, u), v = _(f);
    s.set(v, r[u] = Ht(v, f));
  }
  return {
    c() {
      for (let u = 0; u < e.length; u += 1)
        e[u].c();
      n = ce();
      for (let u = 0; u < r.length; u += 1)
        r[u].c();
      a = Xt();
    },
    m(u, f) {
      for (let v = 0; v < e.length; v += 1)
        e[v] && e[v].m(u, f);
      fe(u, n, f);
      for (let v = 0; v < r.length; v += 1)
        r[v] && r[v].m(u, f);
      fe(u, a, f), c = !0;
    },
    p(u, [f]) {
      f & /*folders, depth, expanded, value, checkedLeaves, folderStates, covered, valueForFolder, checkboxes, toggleItem, toggleFolder, toggleFolderSelection, valueForItem, labelForItem, folderPath, folderLabel*/
      32765 && (o = We(
        /*folders*/
        u[0]
      ), Yt(), e = Ft(e, f, g, 1, u, o, t, n.parentNode, Kl, Bt, n, Mt), Ut()), f & /*covered, checkedLeaves, valueForItem, items, value, labelForItem, checkboxes, depth, toggleItem*/
      21366 && (p = We(
        /*items*/
        u[1]
      ), r = Ft(r, f, _, 1, u, p, s, a.parentNode, Zl, Ht, a, It));
    },
    i(u) {
      if (!c) {
        for (let f = 0; f < o.length; f += 1)
          Ze(e[f]);
        c = !0;
      }
    },
    o(u) {
      for (let f = 0; f < e.length; f += 1)
        et(e[f]);
      c = !1;
    },
    d(u) {
      u && (he(n), he(a));
      for (let f = 0; f < e.length; f += 1)
        e[f].d(u);
      for (let f = 0; f < r.length; f += 1)
        r[f].d(u);
    }
  };
}
function pe(l) {
  return String(l.name || l.path || "");
}
function el(l) {
  return String(l.path || l.name || "");
}
const Xl = () => {
};
function Yl(l, e, t) {
  let { folders: n = [] } = e, { items: r = [] } = e, { depth: s = 0 } = e, { expanded: a } = e, { value: c } = e, { covered: o = !1 } = e, { checkedLeaves: g = null } = e, { folderStates: p = null } = e, { checkboxes: _ = !1 } = e, { toggleItem: u } = e, { toggleFolder: f } = e, { toggleFolderSelection: v } = e, { valueForItem: E } = e, { valueForFolder: M } = e, { labelForItem: D } = e;
  const I = (h) => v(h, o), L = (h) => f(h), X = (h, G) => {
    (G.key === "Enter" || G.key === " ") && (G.preventDefault(), f(h));
  }, q = (h) => u(h, o), b = (h, G) => {
    (G.key === "Enter" || G.key === " ") && (G.preventDefault(), u(h, o));
  };
  return l.$$set = (h) => {
    "folders" in h && t(0, n = h.folders), "items" in h && t(1, r = h.items), "depth" in h && t(2, s = h.depth), "expanded" in h && t(3, a = h.expanded), "value" in h && t(4, c = h.value), "covered" in h && t(5, o = h.covered), "checkedLeaves" in h && t(6, g = h.checkedLeaves), "folderStates" in h && t(7, p = h.folderStates), "checkboxes" in h && t(8, _ = h.checkboxes), "toggleItem" in h && t(9, u = h.toggleItem), "toggleFolder" in h && t(10, f = h.toggleFolder), "toggleFolderSelection" in h && t(11, v = h.toggleFolderSelection), "valueForItem" in h && t(12, E = h.valueForItem), "valueForFolder" in h && t(13, M = h.valueForFolder), "labelForItem" in h && t(14, D = h.labelForItem);
  }, [
    n,
    r,
    s,
    a,
    c,
    o,
    g,
    p,
    _,
    u,
    f,
    v,
    E,
    M,
    D,
    I,
    L,
    X,
    q,
    b
  ];
}
class tl extends Tl {
  constructor(e) {
    super(), ql(this, e, Yl, Ul, Ql, {
      folders: 0,
      items: 1,
      depth: 2,
      expanded: 3,
      value: 4,
      covered: 5,
      checkedLeaves: 6,
      folderStates: 7,
      checkboxes: 8,
      toggleItem: 9,
      toggleFolder: 10,
      toggleFolderSelection: 11,
      valueForItem: 12,
      valueForFolder: 13,
      labelForItem: 14
    });
  }
  get folders() {
    return this.$$.ctx[0];
  }
  set folders(e) {
    this.$$set({ folders: e }), x();
  }
  get items() {
    return this.$$.ctx[1];
  }
  set items(e) {
    this.$$set({ items: e }), x();
  }
  get depth() {
    return this.$$.ctx[2];
  }
  set depth(e) {
    this.$$set({ depth: e }), x();
  }
  get expanded() {
    return this.$$.ctx[3];
  }
  set expanded(e) {
    this.$$set({ expanded: e }), x();
  }
  get value() {
    return this.$$.ctx[4];
  }
  set value(e) {
    this.$$set({ value: e }), x();
  }
  get covered() {
    return this.$$.ctx[5];
  }
  set covered(e) {
    this.$$set({ covered: e }), x();
  }
  get checkedLeaves() {
    return this.$$.ctx[6];
  }
  set checkedLeaves(e) {
    this.$$set({ checkedLeaves: e }), x();
  }
  get folderStates() {
    return this.$$.ctx[7];
  }
  set folderStates(e) {
    this.$$set({ folderStates: e }), x();
  }
  get checkboxes() {
    return this.$$.ctx[8];
  }
  set checkboxes(e) {
    this.$$set({ checkboxes: e }), x();
  }
  get toggleItem() {
    return this.$$.ctx[9];
  }
  set toggleItem(e) {
    this.$$set({ toggleItem: e }), x();
  }
  get toggleFolder() {
    return this.$$.ctx[10];
  }
  set toggleFolder(e) {
    this.$$set({ toggleFolder: e }), x();
  }
  get toggleFolderSelection() {
    return this.$$.ctx[11];
  }
  set toggleFolderSelection(e) {
    this.$$set({ toggleFolderSelection: e }), x();
  }
  get valueForItem() {
    return this.$$.ctx[12];
  }
  set valueForItem(e) {
    this.$$set({ valueForItem: e }), x();
  }
  get valueForFolder() {
    return this.$$.ctx[13];
  }
  set valueForFolder(e) {
    this.$$set({ valueForFolder: e }), x();
  }
  get labelForItem() {
    return this.$$.ctx[14];
  }
  set labelForItem(e) {
    this.$$set({ labelForItem: e }), x();
  }
}
const {
  SvelteComponent: $l,
  action_destroyer: xl,
  append: F,
  attr: d,
  binding_callbacks: Ae,
  check_outros: ot,
  create_component: en,
  destroy_block: tn,
  destroy_component: ln,
  destroy_each: nn,
  detach: R,
  element: P,
  empty: ct,
  ensure_array_like: tt,
  flush: Q,
  group_outros: ht,
  init: rn,
  insert: Z,
  listen: U,
  mount_component: sn,
  noop: Dt,
  null_to_empty: Ct,
  run_all: ft,
  safe_not_equal: an,
  set_data: oe,
  set_input_value: zt,
  space: te,
  stop_propagation: lt,
  svg_element: de,
  text: ee,
  toggle_class: J,
  transition_in: ue,
  transition_out: Ie,
  update_keyed_each: on
} = window.__gradio__svelte__internal, { onDestroy: cn, onMount: hn, tick: Je } = window.__gradio__svelte__internal;
function Et(l, e, t) {
  var o, g, p;
  const n = l.slice();
  n[99] = e[t];
  const r = (
    /*folderStates*/
    (o = n[33]) == null ? void 0 : o[ke(
      /*item*/
      n[99]
    )]
  );
  n[100] = r;
  const s = (
    /*compactSelection*/
    n[16] ? (
      /*item*/
      n[99].search_folder ? (
        /*state*/
        (g = n[100]) == null ? void 0 : g.all
      ) : (
        /*checkedLeaves*/
        n[18].has(Fe(
          /*item*/
          n[99]
        ))
      )
    ) : (
      /*selectedValue*/
      n[15].includes(
        /*item*/
        n[99].search_folder ? ke(
          /*item*/
          n[99]
        ) : Fe(
          /*item*/
          n[99]
        )
      )
    )
  );
  n[101] = s;
  const a = (
    /*item*/
    n[99].search_folder && /*state*/
    ((p = n[100]) == null ? void 0 : p.partial)
  );
  n[102] = a;
  const c = !/*compactSelection*/
  n[16] && il(
    /*item*/
    n[99],
    /*selectedValue*/
    n[15]
  );
  return n[103] = c, n;
}
function Nt(l, e, t) {
  const n = l.slice();
  return n[101] = e[t], n[107] = t, n;
}
function Pt(l) {
  let e, t, n, r, s, a, c, o, g, p, _, u, f, v, E, M, D, I, L, X, q, b = (
    /*show_label*/
    l[6] && /*label*/
    l[4] && At(l)
  ), h = (
    /*compactSelection*/
    l[16] && Tt(l)
  ), G = tt(
    /*chipValues*/
    l[28]
  ), N = [];
  for (let m = 0; m < G.length; m += 1)
    N[m] = Zt(Nt(l, G, m));
  let S = (
    /*compactSelection*/
    l[16] && jt(l)
  ), V = (
    /*compactSelection*/
    (l[16] || /*selectedValue*/
    l[15].length > 0) && qt(l)
  ), B = (
    /*open*/
    l[8] && Ot(l)
  ), W = (
    /*info*/
    l[5] && Wt(l)
  );
  return {
    c() {
      e = P("div"), t = P("div"), b && b.c(), n = te(), r = P("div"), s = P("div"), h && h.c(), a = te();
      for (let m = 0; m < N.length; m += 1)
        N[m].c();
      c = te(), o = P("input"), u = te(), S && S.c(), f = te(), V && V.c(), M = te(), B && B.c(), D = te(), W && W.c(), d(o, "class", "hierarchy-selector-search-input svelte-cc9n63"), d(o, "type", "text"), d(o, "autocomplete", "off"), d(o, "spellcheck", "false"), o.disabled = g = !/*interactive*/
      l[7], d(o, "tabindex", p = /*interactive*/
      l[7] ? 0 : -1), d(o, "placeholder", _ = /*compactSelection*/
      l[16] ? "Search choices…" : (
        /*show_placeholder*/
        l[3] && /*selectedValue*/
        l[15].length === 0 ? (
          /*label*/
          l[4]
        ) : ""
      )), d(
        o,
        "aria-label",
        /*label*/
        l[4]
      ), d(s, "class", "hierarchy-selector-chips svelte-cc9n63"), d(r, "class", "hierarchy-selector-input svelte-cc9n63"), d(r, "role", "combobox"), d(r, "tabindex", v = /*interactive*/
      l[7] ? 0 : -1), d(r, "aria-haspopup", "tree"), d(r, "aria-expanded", E = /*open*/
      l[8] ? "true" : "false"), d(
        r,
        "aria-controls",
        /*panelId*/
        l[31]
      ), J(r, "hierarchy-selector-disabled", !/*interactive*/
      l[7]), d(t, "class", "hierarchy-selector-field svelte-cc9n63"), d(
        e,
        "id",
        /*elem_id*/
        l[0]
      ), d(e, "class", I = Ct(
        /*classes*/
        l[30]
      ) + " svelte-cc9n63"), d(
        e,
        "style",
        /*style*/
        l[29]
      );
    },
    m(m, C) {
      Z(m, e, C), F(e, t), b && b.m(t, null), F(t, n), F(t, r), F(r, s), h && h.m(s, null), F(s, a);
      for (let O = 0; O < N.length; O += 1)
        N[O] && N[O].m(s, null);
      F(s, c), F(s, o), l[75](o), zt(
        o,
        /*searchQuery*/
        l[10]
      ), F(r, u), S && S.m(r, null), F(r, f), V && V.m(r, null), l[77](r), F(t, M), B && B.m(t, null), F(e, D), W && W.m(e, null), l[82](e), L = !0, X || (q = [
        U(
          o,
          "input",
          /*input_input_handler*/
          l[76]
        ),
        U(
          o,
          "focus",
          /*onSearchFocus*/
          l[43]
        ),
        U(
          o,
          "input",
          /*onSearchInput*/
          l[44]
        ),
        U(o, "keydown", lt(
          /*onInputKeydown*/
          l[49]
        )),
        U(
          r,
          "mousedown",
          /*onInputPointerDown*/
          l[45]
        ),
        U(
          r,
          "keydown",
          /*onInputKeydown*/
          l[49]
        )
      ], X = !0);
    },
    p(m, C) {
      if (/*show_label*/
      m[6] && /*label*/
      m[4] ? b ? b.p(m, C) : (b = At(m), b.c(), b.m(t, n)) : b && (b.d(1), b = null), /*compactSelection*/
      m[16] ? h ? h.p(m, C) : (h = Tt(m), h.c(), h.m(s, a)) : h && (h.d(1), h = null), C[0] & /*interactive, draggedIndex, dragOverIndex, chipValues, folderValues*/
      369100928 | C[1] & /*onDragStart, onDragEnd, onDrop, removeValue, displayValue*/
      229648) {
        G = tt(
          /*chipValues*/
          m[28]
        );
        let O;
        for (O = 0; O < G.length; O += 1) {
          const De = Nt(m, G, O);
          N[O] ? N[O].p(De, C) : (N[O] = Zt(De), N[O].c(), N[O].m(s, c));
        }
        for (; O < N.length; O += 1)
          N[O].d(1);
        N.length = G.length;
      }
      (!L || C[0] & /*interactive*/
      128 && g !== (g = !/*interactive*/
      m[7])) && (o.disabled = g), (!L || C[0] & /*interactive*/
      128 && p !== (p = /*interactive*/
      m[7] ? 0 : -1)) && d(o, "tabindex", p), (!L || C[0] & /*compactSelection, show_placeholder, selectedValue, label*/
      98328 && _ !== (_ = /*compactSelection*/
      m[16] ? "Search choices…" : (
        /*show_placeholder*/
        m[3] && /*selectedValue*/
        m[15].length === 0 ? (
          /*label*/
          m[4]
        ) : ""
      ))) && d(o, "placeholder", _), (!L || C[0] & /*label*/
      16) && d(
        o,
        "aria-label",
        /*label*/
        m[4]
      ), C[0] & /*searchQuery*/
      1024 && o.value !== /*searchQuery*/
      m[10] && zt(
        o,
        /*searchQuery*/
        m[10]
      ), /*compactSelection*/
      m[16] ? S ? S.p(m, C) : (S = jt(m), S.c(), S.m(r, f)) : S && (S.d(1), S = null), /*compactSelection*/
      m[16] || /*selectedValue*/
      m[15].length > 0 ? V ? V.p(m, C) : (V = qt(m), V.c(), V.m(r, null)) : V && (V.d(1), V = null), (!L || C[0] & /*interactive*/
      128 && v !== (v = /*interactive*/
      m[7] ? 0 : -1)) && d(r, "tabindex", v), (!L || C[0] & /*open*/
      256 && E !== (E = /*open*/
      m[8] ? "true" : "false")) && d(r, "aria-expanded", E), (!L || C[1] & /*panelId*/
      1) && d(
        r,
        "aria-controls",
        /*panelId*/
        m[31]
      ), (!L || C[0] & /*interactive*/
      128) && J(r, "hierarchy-selector-disabled", !/*interactive*/
      m[7]), /*open*/
      m[8] ? B ? (B.p(m, C), C[0] & /*open*/
      256 && ue(B, 1)) : (B = Ot(m), B.c(), ue(B, 1), B.m(t, null)) : B && (ht(), Ie(B, 1, 1, () => {
        B = null;
      }), ot()), /*info*/
      m[5] ? W ? W.p(m, C) : (W = Wt(m), W.c(), W.m(e, null)) : W && (W.d(1), W = null), (!L || C[0] & /*elem_id*/
      1) && d(
        e,
        "id",
        /*elem_id*/
        m[0]
      ), (!L || C[0] & /*classes*/
      1073741824 && I !== (I = Ct(
        /*classes*/
        m[30]
      ) + " svelte-cc9n63")) && d(e, "class", I), (!L || C[0] & /*style*/
      536870912) && d(
        e,
        "style",
        /*style*/
        m[29]
      );
    },
    i(m) {
      L || (ue(B), L = !0);
    },
    o(m) {
      Ie(B), L = !1;
    },
    d(m) {
      m && R(e), b && b.d(), h && h.d(), nn(N, m), l[75](null), S && S.d(), V && V.d(), l[77](null), B && B.d(), W && W.d(), l[82](null), X = !1, ft(q);
    }
  };
}
function At(l) {
  let e, t;
  return {
    c() {
      e = P("span"), t = ee(
        /*label*/
        l[4]
      ), d(e, "class", "hierarchy-selector-label svelte-cc9n63");
    },
    m(n, r) {
      Z(n, e, r), F(e, t);
    },
    p(n, r) {
      r[0] & /*label*/
      16 && oe(
        t,
        /*label*/
        n[4]
      );
    },
    d(n) {
      n && R(e);
    }
  };
}
function Tt(l) {
  let e, t = (
    /*checkedLeaves*/
    l[18].size + ""
  ), n, r, s = (
    /*leafValues*/
    l[12].size + ""
  ), a, c;
  return {
    c() {
      e = P("span"), n = ee(t), r = ee(" of "), a = ee(s), c = ee(" selected"), d(e, "class", "hierarchy-selector-summary svelte-cc9n63"), d(e, "aria-live", "polite");
    },
    m(o, g) {
      Z(o, e, g), F(e, n), F(e, r), F(e, a), F(e, c);
    },
    p(o, g) {
      g[0] & /*checkedLeaves*/
      262144 && t !== (t = /*checkedLeaves*/
      o[18].size + "") && oe(n, t), g[0] & /*leafValues*/
      4096 && s !== (s = /*leafValues*/
      o[12].size + "") && oe(a, s);
    },
    d(o) {
      o && R(e);
    }
  };
}
function Rt(l) {
  let e, t;
  return {
    c() {
      e = de("svg"), t = de("path"), d(t, "d", "M2.75 6.25h5.4l1.55 1.7h7.55c.55 0 1 .45 1 1v6.3c0 .55-.45 1-1 1H2.75c-.55 0-1-.45-1-1v-8c0-.55.45-1 1-1Z"), d(e, "class", "hierarchy-selector-chip-folder svelte-cc9n63"), d(e, "viewBox", "0 0 20 20"), d(e, "aria-hidden", "true");
    },
    m(n, r) {
      Z(n, e, r), F(e, t);
    },
    d(n) {
      n && R(e);
    }
  };
}
function Zt(l) {
  let e, t = (
    /*folderValues*/
    l[11].has(
      /*selected*/
      l[101]
    )
  ), n, r, s = (
    /*displayValue*/
    l[35](
      /*selected*/
      l[101]
    ) + ""
  ), a, c, o, g, p, _ = t && Rt();
  function u() {
    return (
      /*click_handler*/
      l[70](
        /*index*/
        l[107]
      )
    );
  }
  function f(...M) {
    return (
      /*dragstart_handler*/
      l[71](
        /*index*/
        l[107],
        ...M
      )
    );
  }
  function v(...M) {
    return (
      /*dragover_handler*/
      l[72](
        /*index*/
        l[107],
        ...M
      )
    );
  }
  function E(...M) {
    return (
      /*drop_handler*/
      l[74](
        /*index*/
        l[107],
        ...M
      )
    );
  }
  return {
    c() {
      e = P("span"), _ && _.c(), n = te(), r = P("span"), a = ee(s), c = te(), o = P("button"), o.textContent = "x", d(r, "class", "hierarchy-selector-chip-text svelte-cc9n63"), d(o, "type", "button"), d(o, "class", "hierarchy-selector-remove svelte-cc9n63"), d(o, "aria-label", "Remove"), d(e, "class", "hierarchy-selector-chip svelte-cc9n63"), d(e, "role", "listitem"), d(
        e,
        "draggable",
        /*interactive*/
        l[7]
      ), J(
        e,
        "hierarchy-selector-chip-dragging",
        /*draggedIndex*/
        l[25] === /*index*/
        l[107]
      ), J(
        e,
        "hierarchy-selector-chip-over",
        /*dragOverIndex*/
        l[26] === /*index*/
        l[107]
      );
    },
    m(M, D) {
      Z(M, e, D), _ && _.m(e, null), F(e, n), F(e, r), F(r, a), F(e, c), F(e, o), g || (p = [
        U(o, "click", lt(u)),
        U(e, "dragstart", f),
        U(
          e,
          "dragend",
          /*onDragEnd*/
          l[47]
        ),
        U(e, "dragover", v),
        U(
          e,
          "dragleave",
          /*dragleave_handler*/
          l[73]
        ),
        U(e, "drop", E)
      ], g = !0);
    },
    p(M, D) {
      l = M, D[0] & /*folderValues, chipValues*/
      268437504 && (t = /*folderValues*/
      l[11].has(
        /*selected*/
        l[101]
      )), t ? _ || (_ = Rt(), _.c(), _.m(e, n)) : _ && (_.d(1), _ = null), D[0] & /*chipValues*/
      268435456 && s !== (s = /*displayValue*/
      l[35](
        /*selected*/
        l[101]
      ) + "") && oe(a, s), D[0] & /*interactive*/
      128 && d(
        e,
        "draggable",
        /*interactive*/
        l[7]
      ), D[0] & /*draggedIndex*/
      33554432 && J(
        e,
        "hierarchy-selector-chip-dragging",
        /*draggedIndex*/
        l[25] === /*index*/
        l[107]
      ), D[0] & /*dragOverIndex*/
      67108864 && J(
        e,
        "hierarchy-selector-chip-over",
        /*dragOverIndex*/
        l[26] === /*index*/
        l[107]
      );
    },
    d(M) {
      M && R(e), _ && _.d(), g = !1, ft(p);
    }
  };
}
function jt(l) {
  let e, t, n, r, s;
  return {
    c() {
      e = P("button"), t = ee("Select all"), d(e, "type", "button"), d(e, "class", "hierarchy-selector-clear svelte-cc9n63"), d(e, "aria-label", "Select all choices"), e.disabled = n = !/*interactive*/
      l[7] || /*checkedLeaves*/
      l[18].size === /*leafValues*/
      l[12].size;
    },
    m(a, c) {
      Z(a, e, c), F(e, t), r || (s = U(e, "click", lt(
        /*selectAllValues*/
        l[41]
      )), r = !0);
    },
    p(a, c) {
      c[0] & /*interactive, checkedLeaves, leafValues*/
      266368 && n !== (n = !/*interactive*/
      a[7] || /*checkedLeaves*/
      a[18].size === /*leafValues*/
      a[12].size) && (e.disabled = n);
    },
    d(a) {
      a && R(e), r = !1, s();
    }
  };
}
function qt(l) {
  let e, t = (
    /*compactSelection*/
    l[16] ? "Clear" : "x"
  ), n, r, s, a;
  return {
    c() {
      e = P("button"), n = ee(t), d(e, "type", "button"), d(e, "class", "hierarchy-selector-clear svelte-cc9n63"), d(e, "aria-label", "Clear selection"), e.disabled = r = /*compactSelection*/
      l[16] && (!/*interactive*/
      l[7] || /*selectedValue*/
      l[15].length === 0);
    },
    m(c, o) {
      Z(c, e, o), F(e, n), s || (a = U(e, "click", lt(
        /*clearValues*/
        l[40]
      )), s = !0);
    },
    p(c, o) {
      o[0] & /*compactSelection*/
      65536 && t !== (t = /*compactSelection*/
      c[16] ? "Clear" : "x") && oe(n, t), o[0] & /*compactSelection, interactive, selectedValue*/
      98432 && r !== (r = /*compactSelection*/
      c[16] && (!/*interactive*/
      c[7] || /*selectedValue*/
      c[15].length === 0)) && (e.disabled = r);
    },
    d(c) {
      c && R(e), s = !1, a();
    }
  };
}
function Ot(l) {
  let e, t, n, r, s, a, c;
  const o = [un, fn], g = [];
  function p(_, u) {
    return (
      /*searchMode*/
      _[17] ? 0 : 1
    );
  }
  return n = p(l), r = g[n] = o[n](l), {
    c() {
      e = P("div"), t = P("div"), r.c(), d(t, "class", "hierarchy-selector-panel-content svelte-cc9n63"), d(
        e,
        "id",
        /*panelId*/
        l[31]
      ), d(e, "class", "hierarchy-selector-panel svelte-cc9n63"), d(
        e,
        "style",
        /*panelStyle*/
        l[27]
      );
    },
    m(_, u) {
      Z(_, e, u), F(e, t), g[n].m(t, null), l[80](t), l[81](e), s = !0, a || (c = xl(Mn.call(null, e)), a = !0);
    },
    p(_, u) {
      let f = n;
      n = p(_), n === f ? g[n].p(_, u) : (ht(), Ie(g[f], 1, 1, () => {
        g[f] = null;
      }), ot(), r = g[n], r ? r.p(_, u) : (r = g[n] = o[n](_), r.c()), ue(r, 1), r.m(t, null)), (!s || u[1] & /*panelId*/
      1) && d(
        e,
        "id",
        /*panelId*/
        _[31]
      ), (!s || u[0] & /*panelStyle*/
      134217728) && d(
        e,
        "style",
        /*panelStyle*/
        _[27]
      );
    },
    i(_) {
      s || (ue(r), s = !0);
    },
    o(_) {
      Ie(r), s = !1;
    },
    d(_) {
      _ && R(e), g[n].d(), l[80](null), l[81](null), a = !1, c();
    }
  };
}
function fn(l) {
  let e, t;
  return e = new tl({
    props: {
      folders: (
        /*normalizedHierarchy*/
        l[14].folders || []
      ),
      items: (
        /*normalizedHierarchy*/
        l[14].items || []
      ),
      depth: 0,
      expanded: (
        /*expanded*/
        l[9]
      ),
      value: (
        /*selectedValue*/
        l[15]
      ),
      checkedLeaves: (
        /*checkedLeaves*/
        l[18]
      ),
      folderStates: (
        /*folderStates*/
        l[33]
      ),
      checkboxes: (
        /*checkboxes*/
        l[32]
      ),
      toggleItem: (
        /*toggleItem*/
        l[36]
      ),
      toggleFolder: (
        /*toggleFolder*/
        l[42]
      ),
      toggleFolderSelection: (
        /*toggleFolderSelection*/
        l[37]
      ),
      valueForItem: Fe,
      valueForFolder: ke,
      labelForItem: _e
    }
  }), {
    c() {
      en(e.$$.fragment);
    },
    m(n, r) {
      sn(e, n, r), t = !0;
    },
    p(n, r) {
      const s = {};
      r[0] & /*normalizedHierarchy*/
      16384 && (s.folders = /*normalizedHierarchy*/
      n[14].folders || []), r[0] & /*normalizedHierarchy*/
      16384 && (s.items = /*normalizedHierarchy*/
      n[14].items || []), r[0] & /*expanded*/
      512 && (s.expanded = /*expanded*/
      n[9]), r[0] & /*selectedValue*/
      32768 && (s.value = /*selectedValue*/
      n[15]), r[0] & /*checkedLeaves*/
      262144 && (s.checkedLeaves = /*checkedLeaves*/
      n[18]), r[1] & /*folderStates*/
      4 && (s.folderStates = /*folderStates*/
      n[33]), r[1] & /*checkboxes*/
      2 && (s.checkboxes = /*checkboxes*/
      n[32]), e.$set(s);
    },
    i(n) {
      t || (ue(e.$$.fragment, n), t = !0);
    },
    o(n) {
      Ie(e.$$.fragment, n), t = !1;
    },
    d(n) {
      ln(e, n);
    }
  };
}
function un(l) {
  let e;
  function t(s, a) {
    return (
      /*searchResults*/
      s[13].length ? _n : dn
    );
  }
  let n = t(l), r = n(l);
  return {
    c() {
      r.c(), e = ct();
    },
    m(s, a) {
      r.m(s, a), Z(s, e, a);
    },
    p(s, a) {
      n === (n = t(s)) && r ? r.p(s, a) : (r.d(1), r = n(s), r && (r.c(), r.m(e.parentNode, e)));
    },
    i: Dt,
    o: Dt,
    d(s) {
      s && R(e), r.d(s);
    }
  };
}
function dn(l) {
  let e, t;
  return {
    c() {
      e = P("div"), t = ee(
        /*search_empty_label*/
        l[2]
      ), d(e, "class", "hierarchy-search-empty svelte-cc9n63");
    },
    m(n, r) {
      Z(n, e, r), F(e, t);
    },
    p(n, r) {
      r[0] & /*search_empty_label*/
      4 && oe(
        t,
        /*search_empty_label*/
        n[2]
      );
    },
    d(n) {
      n && R(e);
    }
  };
}
function _n(l) {
  let e = [], t = /* @__PURE__ */ new Map(), n, r = tt(
    /*searchResults*/
    l[13]
  );
  const s = (a) => (
    /*item*/
    a[99].search_key
  );
  for (let a = 0; a < r.length; a += 1) {
    let c = Et(l, r, a), o = s(c);
    t.set(o, e[a] = Qt(o, c));
  }
  return {
    c() {
      for (let a = 0; a < e.length; a += 1)
        e[a].c();
      n = ct();
    },
    m(a, c) {
      for (let o = 0; o < e.length; o += 1)
        e[o] && e[o].m(a, c);
      Z(a, n, c);
    },
    p(a, c) {
      c[0] & /*compactSelection, searchResults, selectedValue, checkedLeaves, breadcrumbMode*/
      892928 | c[1] & /*folderStates, selectedLabelForItem, checkboxes, toggleEntry*/
      142 && (r = tt(
        /*searchResults*/
        a[13]
      ), e = on(e, c, s, 1, a, r, t, n.parentNode, tn, Qt, n, Et));
    },
    d(a) {
      a && R(n);
      for (let c = 0; c < e.length; c += 1)
        e[c].d(a);
    }
  };
}
function Gt(l) {
  let e, t, n, r;
  return {
    c() {
      e = P("span"), t = de("svg"), n = de("path"), d(n, "d", r = /*partial*/
      l[102] ? "M3.5 8h9" : "M3.5 8.3l3 3 6-6.6"), d(t, "viewBox", "0 0 16 16"), d(e, "class", "hierarchy-check"), d(e, "aria-hidden", "true"), J(
        e,
        "hierarchy-check-on",
        /*selected*/
        l[101]
      ), J(
        e,
        "hierarchy-check-partial",
        /*partial*/
        l[102]
      ), J(
        e,
        "hierarchy-check-covered",
        /*covered*/
        l[103] && !/*selected*/
        l[101]
      );
    },
    m(s, a) {
      Z(s, e, a), F(e, t), F(t, n);
    },
    p(s, a) {
      a[0] & /*searchResults*/
      8192 | a[1] & /*folderStates*/
      4 && r !== (r = /*partial*/
      s[102] ? "M3.5 8h9" : "M3.5 8.3l3 3 6-6.6") && d(n, "d", r), a[0] & /*compactSelection, searchResults, checkedLeaves, selectedValue*/
      368640 | a[1] & /*folderStates*/
      4 && J(
        e,
        "hierarchy-check-on",
        /*selected*/
        s[101]
      ), a[0] & /*searchResults*/
      8192 | a[1] & /*folderStates*/
      4 && J(
        e,
        "hierarchy-check-partial",
        /*partial*/
        s[102]
      ), a[0] & /*compactSelection, searchResults, selectedValue, checkedLeaves*/
      368640 | a[1] & /*folderStates*/
      4 && J(
        e,
        "hierarchy-check-covered",
        /*covered*/
        s[103] && !/*selected*/
        s[101]
      );
    },
    d(s) {
      s && R(e);
    }
  };
}
function mn(l) {
  let e, t;
  return {
    c() {
      e = de("path"), t = de("path"), d(e, "d", "M5.25 2.75h6.05L15.75 7.2v10.05H5.25V2.75Z"), d(t, "d", "M11.25 2.95V7.3h4.3");
    },
    m(n, r) {
      Z(n, e, r), Z(n, t, r);
    },
    d(n) {
      n && (R(e), R(t));
    }
  };
}
function gn(l) {
  let e, t;
  return {
    c() {
      e = de("path"), t = de("path"), d(e, "d", "M2.75 6.25h5.4l1.55 1.7h7.55c.55 0 1 .45 1 1v6.3c0 .55-.45 1-1 1H2.75c-.55 0-1-.45-1-1v-8c0-.55.45-1 1-1Z"), d(t, "d", "M2.25 7.95V5.6c0-.55.45-1 1-1h4.5l1.35 1.65");
    },
    m(n, r) {
      Z(n, e, r), Z(n, t, r);
    },
    d(n) {
      n && (R(e), R(t));
    }
  };
}
function bn(l) {
  let e, t, n = _e(
    /*item*/
    l[99]
  ) + "", r, s, a = (
    /*item*/
    l[99].search_path && Kt(l)
  );
  return {
    c() {
      e = P("span"), t = P("span"), r = ee(n), s = te(), a && a.c(), d(t, "class", "hierarchy-search-name svelte-cc9n63"), d(e, "class", "hierarchy-search-label svelte-cc9n63");
    },
    m(c, o) {
      Z(c, e, o), F(e, t), F(t, r), F(e, s), a && a.m(e, null);
    },
    p(c, o) {
      o[0] & /*searchResults*/
      8192 && n !== (n = _e(
        /*item*/
        c[99]
      ) + "") && oe(r, n), /*item*/
      c[99].search_path ? a ? a.p(c, o) : (a = Kt(c), a.c(), a.m(e, null)) : a && (a.d(1), a = null);
    },
    d(c) {
      c && R(e), a && a.d();
    }
  };
}
function pn(l) {
  let e, t = (
    /*item*/
    l[99].search_display + ""
  ), n;
  return {
    c() {
      e = P("span"), n = ee(t), d(e, "class", "hierarchy-search-label hierarchy-search-name svelte-cc9n63");
    },
    m(r, s) {
      Z(r, e, s), F(e, n);
    },
    p(r, s) {
      s[0] & /*searchResults*/
      8192 && t !== (t = /*item*/
      r[99].search_display + "") && oe(n, t);
    },
    d(r) {
      r && R(e);
    }
  };
}
function Kt(l) {
  let e, t, n = (
    /*item*/
    l[99].search_path + ""
  ), r, s;
  return {
    c() {
      e = P("span"), t = ee("["), r = ee(n), s = ee("]"), d(e, "class", "hierarchy-search-path svelte-cc9n63");
    },
    m(a, c) {
      Z(a, e, c), F(e, t), F(e, r), F(e, s);
    },
    p(a, c) {
      c[0] & /*searchResults*/
      8192 && n !== (n = /*item*/
      a[99].search_path + "") && oe(r, n);
    },
    d(a) {
      a && R(e);
    }
  };
}
function Qt(l, e) {
  let t, n, r, s, a, c, o, g, p, _, u, f = (
    /*checkboxes*/
    e[32] && Gt(e)
  );
  function v(b, h) {
    return (
      /*item*/
      b[99].search_folder ? gn : mn
    );
  }
  let E = v(e), M = E(e);
  function D(b, h) {
    return (
      /*breadcrumbMode*/
      b[19] ? pn : bn
    );
  }
  let I = D(e), L = I(e);
  function X() {
    return (
      /*click_handler_1*/
      e[78](
        /*item*/
        e[99],
        /*covered*/
        e[103]
      )
    );
  }
  function q(...b) {
    return (
      /*keydown_handler*/
      e[79](
        /*item*/
        e[99],
        /*covered*/
        e[103],
        ...b
      )
    );
  }
  return {
    key: l,
    first: null,
    c() {
      t = P("div"), n = P("span"), r = te(), f && f.c(), s = te(), a = de("svg"), M.c(), c = te(), L.c(), o = te(), d(n, "class", "hierarchy-search-spacer svelte-cc9n63"), d(a, "class", "hierarchy-search-icon svelte-cc9n63"), d(a, "viewBox", "0 0 20 20"), d(a, "aria-hidden", "true"), d(t, "class", "hierarchy-search-row svelte-cc9n63"), d(t, "title", g = /*covered*/
      e[103] && !/*selected*/
      e[101] ? "Included by a selected folder" : (
        /*item*/
        e[99].search_display || /*selectedLabelForItem*/
        e[34](
          /*item*/
          e[99]
        )
      )), d(t, "role", "button"), d(t, "tabindex", "0"), d(t, "aria-pressed", p = /*partial*/
      e[102] ? "mixed" : !!/*selected*/
      e[101]), J(
        t,
        "hierarchy-search-row-check",
        /*checkboxes*/
        e[32]
      ), J(
        t,
        "hierarchy-search-row-selected",
        /*selected*/
        e[101]
      ), J(
        t,
        "hierarchy-search-row-covered",
        /*covered*/
        e[103] && !/*selected*/
        e[101]
      ), this.first = t;
    },
    m(b, h) {
      Z(b, t, h), F(t, n), F(t, r), f && f.m(t, null), F(t, s), F(t, a), M.m(a, null), F(t, c), L.m(t, null), F(t, o), _ || (u = [
        U(t, "click", X),
        U(t, "keydown", q)
      ], _ = !0);
    },
    p(b, h) {
      e = b, /*checkboxes*/
      e[32] ? f ? f.p(e, h) : (f = Gt(e), f.c(), f.m(t, s)) : f && (f.d(1), f = null), E !== (E = v(e)) && (M.d(1), M = E(e), M && (M.c(), M.m(a, null))), I === (I = D(e)) && L ? L.p(e, h) : (L.d(1), L = I(e), L && (L.c(), L.m(t, o))), h[0] & /*compactSelection, searchResults, selectedValue, checkedLeaves*/
      368640 | h[1] & /*folderStates*/
      4 && g !== (g = /*covered*/
      e[103] && !/*selected*/
      e[101] ? "Included by a selected folder" : (
        /*item*/
        e[99].search_display || /*selectedLabelForItem*/
        e[34](
          /*item*/
          e[99]
        )
      )) && d(t, "title", g), h[0] & /*searchResults, compactSelection, checkedLeaves, selectedValue*/
      368640 | h[1] & /*folderStates*/
      4 && p !== (p = /*partial*/
      e[102] ? "mixed" : !!/*selected*/
      e[101]) && d(t, "aria-pressed", p), h[1] & /*checkboxes*/
      2 && J(
        t,
        "hierarchy-search-row-check",
        /*checkboxes*/
        e[32]
      ), h[0] & /*compactSelection, searchResults, checkedLeaves, selectedValue*/
      368640 | h[1] & /*folderStates*/
      4 && J(
        t,
        "hierarchy-search-row-selected",
        /*selected*/
        e[101]
      ), h[0] & /*compactSelection, searchResults, selectedValue, checkedLeaves*/
      368640 | h[1] & /*folderStates*/
      4 && J(
        t,
        "hierarchy-search-row-covered",
        /*covered*/
        e[103] && !/*selected*/
        e[101]
      );
    },
    d(b) {
      b && R(t), f && f.d(), M.d(), L.d(), _ = !1, ft(u);
    }
  };
}
function Wt(l) {
  let e, t;
  return {
    c() {
      e = P("div"), t = ee(
        /*info*/
        l[5]
      ), d(e, "class", "hierarchy-selector-info svelte-cc9n63");
    },
    m(n, r) {
      Z(n, e, r), F(e, t);
    },
    p(n, r) {
      r[0] & /*info*/
      32 && oe(
        t,
        /*info*/
        n[5]
      );
    },
    d(n) {
      n && R(e);
    }
  };
}
function kn(l) {
  let e, t, n = (
    /*visible*/
    l[1] && Pt(l)
  );
  return {
    c() {
      n && n.c(), e = ct();
    },
    m(r, s) {
      n && n.m(r, s), Z(r, e, s), t = !0;
    },
    p(r, s) {
      /*visible*/
      r[1] ? n ? (n.p(r, s), s[0] & /*visible*/
      2 && ue(n, 1)) : (n = Pt(r), n.c(), ue(n, 1), n.m(e.parentNode, e)) : n && (ht(), Ie(n, 1, 1, () => {
        n = null;
      }), ot());
    },
    i(r) {
      t || (ue(n), t = !0);
    },
    o(r) {
      Ie(n), t = !1;
    },
    d(r) {
      r && R(e), n && n.d(r);
    }
  };
}
const Ue = 28, Te = 8, Xe = 6, Re = 8;
function $e(l) {
  return Array.isArray(l) ? l.map((e) => String(e)) : l == null || l === "" ? [] : [String(l)];
}
function Ye(l, e) {
  return [...new Set($e(l).filter((t) => e.has(t)))];
}
function vn(l, e) {
  const t = {
    folders: (l == null ? void 0 : l.folders) || [],
    items: (l == null ? void 0 : l.items) || []
  };
  return e ? {
    folders: nl(t.folders),
    items: rl(t.items)
  } : ll(t);
}
function ll(l) {
  return {
    ...l,
    folders: (l.folders || []).map((e) => ll(e)),
    items: (l.items || []).map((e) => ({ ...e }))
  };
}
function nl(l) {
  return l.map((e) => ({
    ...e,
    folders: nl(e.folders || []),
    items: rl(e.items || [])
  })).sort((e, t) => je(e).localeCompare(je(t), void 0, { sensitivity: "base" }));
}
function rl(l) {
  return l.map((e) => ({ ...e })).sort((e, t) => _e(e).localeCompare(_e(t), void 0, { sensitivity: "base" }));
}
function je(l) {
  return String(l.name || l.path || "");
}
function _e(l) {
  return String(l.name || l.path || l.value || "");
}
function Fe(l) {
  return String(l.value || l.path || l.name || "");
}
function ke(l) {
  return l.value === void 0 || l.value === null ? "" : String(l.value);
}
function yn(l) {
  const e = {}, t = /* @__PURE__ */ new Set(), n = {}, r = /* @__PURE__ */ new Set();
  function s(c, o) {
    e[c] || (e[c] = []), e[c].push(o);
  }
  function a(c, o) {
    const g = /* @__PURE__ */ new Set();
    for (const p of c.items || []) {
      const _ = Fe(p);
      s(_, o), r.add(_), g.add(_);
    }
    for (const p of c.folders || []) {
      const _ = ke(p);
      _ && (s(_, o), t.add(_));
      const u = a(p, _ ? [...o, _] : o);
      for (const f of u) g.add(f);
      _ && (n[_] = [.../* @__PURE__ */ new Set([...n[_] || [], ...u])]);
    }
    return g;
  }
  return a(l, []), {
    ancestorsByValue: e,
    folderValues: t,
    membersByFolder: n,
    leafValues: r
  };
}
function wn(l, e) {
  const t = {};
  for (const [n, r] of Object.entries(l)) {
    const s = r.filter((a) => e.has(a)).length;
    t[n] = {
      all: r.length > 0 && s === r.length,
      partial: s > 0 && s < r.length
    };
  }
  return t;
}
function il(l, e) {
  return l.search_ancestors.some((t) => e.includes(t));
}
function Jt(l, e = "") {
  const t = String(l.path || "");
  if (t) return t;
  const n = je(l);
  return e && n ? `${e}/${n}` : n;
}
function st(l, e = "") {
  const t = String(l.path || "");
  if (t) return t;
  const n = _e(l);
  return e && n ? `${e}/${n}` : n;
}
function Sn(l) {
  return String(l || "").split("/").map((e) => e.trim()).filter(Boolean);
}
function Fn(l, e) {
  return l.map((t) => {
    const n = String(t.search_name || _e(t)), r = String(t.search_path || ""), s = String(t.search_text || n), a = String(t.search_display || n);
    return {
      item: t,
      index: s.toLowerCase().indexOf(e),
      name: a,
      sort_name: s,
      path: r
    };
  }).filter((t) => t.index > -1).sort((t, n) => t.index - n.index || t.sort_name.localeCompare(n.sort_name, void 0, { sensitivity: "base" }) || t.path.localeCompare(n.path, void 0, { sensitivity: "base" })).map((t) => t.item);
}
function In(l) {
  return l.replace(/\\/g, "/").replace(/\.[^/.]+$/, "");
}
function Mn(l) {
  return document.body.appendChild(l), {
    destroy() {
      l.remove();
    }
  };
}
function Ln(l, e, t) {
  let n, r, s, a, c, o, g, p, _, u, f, v, E, M, D, I, L, X, q, { elem_id: b = "" } = e, { elem_classes: h = [] } = e, { visible: G = !0 } = e, { value: N = [] } = e, { hierarchy: S = { folders: [], items: [] } } = e, { height: V = 10 } = e, { display_mode: B = "file" } = e, { breadcrumb_separator: W = " " } = e, { sort_hierarchy: m = !0 } = e, { search_empty_label: C = "No matches" } = e, { show_placeholder: O = !1 } = e, { label: De = "Hierarchy Selector" } = e, { info: ut = void 0 } = e, { show_label: dt = !0 } = e, { container: nt = !0 } = e, { scale: qe = null } = e, { min_width: Oe = void 0 } = e, { interactive: re = !0 } = e, { gradio: z } = e, Me, Ce, ye, Le, ze, Be = !1, Ve = !1, we = /* @__PURE__ */ new Set(), ne = "", Se = null, Ee = null, _t = {}, mt = {}, Ge = /* @__PURE__ */ new Set(), Ne = {}, me = /* @__PURE__ */ new Set(), gt = "";
  const sl = `hierarchy-selector-${Math.random().toString(36).slice(2)}`;
  function al(i) {
    return rt(i);
  }
  function ol(i, k, w) {
    const H = {};
    function j(le, Y = "") {
      for (const $ of le.items || []) H[Fe($)] = rt($, Y);
      for (const $ of le.folders || []) {
        const K = Jt($, Y);
        ke($) && (H[ke($)] = Pe(K)), j($, K);
      }
    }
    return j(i), H;
  }
  function cl(i, k) {
    const w = mt[i];
    return !!w && w.every((H) => H.some((j) => k.has(j)));
  }
  function hl(i) {
    const k = new Set(i);
    return i.filter((w) => !cl(w, k));
  }
  function fl(i) {
    const k = Sn(i);
    return k.length ? k.join(W) : String(i || "");
  }
  function Pe(i) {
    return a ? fl(i) : i;
  }
  function rt(i, k = "") {
    return Pe(i.display_path || st(i, k) || String(i.value || ""));
  }
  function ul(i, k = "") {
    return a ? Pe(st(i, k)) : String(i.search_name || _e(i));
  }
  function dl(i, k, w) {
    const H = [];
    function j(le, Y = "", $ = []) {
      for (const K of le.items || []) {
        const se = st(K, Y), be = se.lastIndexOf("/"), Al = be > -1 ? se.slice(0, be) : Y;
        H.push({
          ...K,
          search_key: `i:${Fe(K)}`,
          search_ancestors: $,
          search_name: K.search_name || _e(K),
          search_path: Al,
          search_text: ul(K, Y),
          search_display: rt(K, Y)
        });
      }
      for (const K of le.folders || []) {
        const se = Jt(K, Y), be = ke(K);
        be && H.push({
          ...K,
          search_folder: !0,
          search_key: `f:${se}`,
          search_ancestors: $,
          search_name: je(K),
          search_path: Y,
          search_text: a ? Pe(se) : je(K),
          search_display: Pe(se)
        }), j(K, se, be ? [...$, be] : $);
      }
    }
    return j(i), H;
  }
  function _l(i) {
    return _t[i] || In(i);
  }
  function ie(i, k = "change", w = void 0) {
    var H, j, le;
    t(50, N = r ? Ye(i, me) : $e(i)), (H = z == null ? void 0 : z.dispatch) == null || H.call(z, "input"), k === "select" && ((j = z == null ? void 0 : z.dispatch) == null || j.call(z, "select", w)), (le = z == null ? void 0 : z.dispatch) == null || le.call(z, "change"), Je().then(ge);
  }
  function bt(i, k = !1) {
    if (!re) return;
    const w = Fe(i);
    if (r) {
      const H = o.has(w);
      ie(
        H ? n.filter((j) => j !== w) : [...n, w],
        "select",
        { value: w, selected: !H }
      );
      return;
    }
    n.includes(w) ? ie(n.filter((H) => H !== w), "select", { value: w, selected: !1 }) : k || ie([...n, w], "select", { value: w, selected: !0 });
  }
  function pt(i, k = !1) {
    if (!re) return;
    const w = ke(i);
    if (r) {
      const H = Ye(Ne[w] || [], me);
      if (!w || H.length === 0) return;
      const j = H.every((Y) => o.has(Y)), le = j ? n.filter((Y) => !H.includes(Y)) : [...n, ...H];
      ie(le, "select", { value: H, selected: !j });
      return;
    }
    n.includes(w) ? ie(n.filter((H) => H !== w), "select", { value: w, selected: !1 }) : k || ie(hl([...n, w]), "select", { value: w, selected: !0 });
  }
  function Ke(i, k) {
    i.search_folder ? pt(i, k) : bt(i, k);
  }
  function it(i) {
    if (!re) return;
    const k = n.filter((w, H) => H !== i);
    ie(k, "select", {
      value: n[i],
      selected: !1
    });
  }
  function ml() {
    if (!re || n.length === 0) return;
    const i = n;
    t(10, ne = ""), ie([], "select", { value: i, selected: !1 });
  }
  function gl() {
    if (!re || !r) return;
    const i = [...me];
    ie(i, "select", { value: i, selected: !0 });
  }
  function bl(i) {
    we.has(i) ? we.delete(i) : we.add(i), t(9, we = new Set(we)), Je().then(ge);
  }
  function ge() {
    if (!Ce || !Be) return;
    const i = Ce.getBoundingClientRect(), k = Math.max(Ue + Te, ze ? Math.ceil(ze.scrollHeight + Te) : Ue + Te), w = D ? k : L, H = i.top - Re - Xe, j = window.innerHeight - i.bottom - Re - Xe, le = H < w && j > H, Y = Math.max(Ue + Te, le ? j : H), $ = Math.min(w, Y), K = le ? i.bottom + Xe : Math.max(Re, i.top - $ - Xe), se = Math.max(Re, i.left), be = Math.max(240, Math.min(i.width, window.innerWidth - se - Re));
    t(27, gt = `top:${Math.round(K)}px;left:${Math.round(se)}px;width:${Math.round(be)}px;height:${Math.round($)}px;`);
  }
  function Qe() {
    var k;
    if (!re) return;
    const i = Ve;
    t(8, Be = !0), t(62, Ve = !0), i || (k = z == null ? void 0 : z.dispatch) == null || k.call(z, "focus"), Je().then(() => {
      ye == null || ye.focus(), ge();
    });
  }
  function kt() {
    var i;
    !Be && !Ve || (t(8, Be = !1), t(62, Ve = !1), t(10, ne = ""), (i = z == null ? void 0 : z.dispatch) == null || i.call(z, "blur"));
  }
  function pl() {
    Qe();
  }
  function kl(i) {
    t(10, ne = i.currentTarget.value), Qe();
  }
  function vl(i) {
    var k, w, H, j;
    !re || i.target === ye || (w = (k = i.target).closest) != null && w.call(k, "button") || (j = (H = i.target).closest) != null && j.call(H, ".hierarchy-selector-chip") || (i.preventDefault(), Qe());
  }
  function vt(i) {
    Me != null && Me.contains(i.target) || Le != null && Le.contains(i.target) || kt();
  }
  function yt(i, k) {
    var w;
    re && (t(25, Se = i), (w = k.dataTransfer) == null || w.setData("text/plain", String(i)), k.dataTransfer && (k.dataTransfer.effectAllowed = "move"));
  }
  function yl() {
    t(25, Se = null), t(26, Ee = null);
  }
  function wt(i, k) {
    if (k.preventDefault(), Se === null || Se === i) return;
    const w = [...n], [H] = w.splice(Se, 1);
    w.splice(i, 0, H), t(25, Se = null), t(26, Ee = null), ie(w);
  }
  function wl(i) {
    i.key === "Escape" ? (i.preventDefault(), ne ? t(10, ne = "") : kt()) : i.key === "Enter" && f && v.length ? (i.preventDefault(), Ke(v[0], il(v[0], n))) : i.key === "ArrowDown" ? (i.preventDefault(), Qe()) : i.key === "Backspace" && !ne && p.length && it(n.length - 1);
  }
  function Sl() {
    return r ? Ye(N, me) : $e(N);
  }
  hn(() => {
    document.addEventListener("pointerdown", vt, !0), window.addEventListener("resize", ge), window.addEventListener("scroll", ge, !0);
  }), cn(() => {
    document.removeEventListener("pointerdown", vt, !0), window.removeEventListener("resize", ge), window.removeEventListener("scroll", ge, !0);
  });
  const Fl = (i) => it(i), Il = (i, k) => yt(i, k), Ml = (i, k) => {
    k.preventDefault(), t(26, Ee = i);
  }, Ll = () => t(26, Ee = null), Bl = (i, k) => wt(i, k);
  function Vl(i) {
    Ae[i ? "unshift" : "push"](() => {
      ye = i, t(22, ye);
    });
  }
  function Hl() {
    ne = this.value, t(10, ne);
  }
  function Dl(i) {
    Ae[i ? "unshift" : "push"](() => {
      Ce = i, t(21, Ce);
    });
  }
  const Cl = (i, k) => Ke(i, k), zl = (i, k, w) => {
    (w.key === "Enter" || w.key === " ") && (w.preventDefault(), Ke(i, k));
  };
  function El(i) {
    Ae[i ? "unshift" : "push"](() => {
      ze = i, t(24, ze);
    });
  }
  function Nl(i) {
    Ae[i ? "unshift" : "push"](() => {
      Le = i, t(23, Le);
    });
  }
  function Pl(i) {
    Ae[i ? "unshift" : "push"](() => {
      Me = i, t(20, Me);
    });
  }
  return l.$$set = (i) => {
    "elem_id" in i && t(0, b = i.elem_id), "elem_classes" in i && t(51, h = i.elem_classes), "visible" in i && t(1, G = i.visible), "value" in i && t(50, N = i.value), "hierarchy" in i && t(52, S = i.hierarchy), "height" in i && t(53, V = i.height), "display_mode" in i && t(54, B = i.display_mode), "breadcrumb_separator" in i && t(55, W = i.breadcrumb_separator), "sort_hierarchy" in i && t(56, m = i.sort_hierarchy), "search_empty_label" in i && t(2, C = i.search_empty_label), "show_placeholder" in i && t(3, O = i.show_placeholder), "label" in i && t(4, De = i.label), "info" in i && t(5, ut = i.info), "show_label" in i && t(6, dt = i.show_label), "container" in i && t(57, nt = i.container), "scale" in i && t(58, qe = i.scale), "min_width" in i && t(59, Oe = i.min_width), "interactive" in i && t(7, re = i.interactive), "gradio" in i && t(60, z = i.gradio);
  }, l.$$.update = () => {
    l.$$.dirty[1] & /*hierarchy*/
    2097152 && t(16, r = (S == null ? void 0 : S.compact_selection) === !0), l.$$.dirty[1] & /*hierarchy, sort_hierarchy*/
    35651584 && t(14, s = vn(S, m)), l.$$.dirty[0] & /*normalizedHierarchy*/
    16384 && t(11, { ancestorsByValue: mt, folderValues: Ge, membersByFolder: Ne, leafValues: me } = yn(s), Ge, (t(63, Ne), t(14, s), t(52, S), t(56, m)), (t(12, me), t(14, s), t(52, S), t(56, m))), l.$$.dirty[0] & /*compactSelection, leafValues*/
    69632 | l.$$.dirty[1] & /*value*/
    524288 && t(15, n = r ? Ye(N, me) : $e(N)), l.$$.dirty[1] & /*display_mode*/
    8388608 && t(19, a = B === "breadcrumb"), l.$$.dirty[0] & /*normalizedHierarchy, breadcrumbMode*/
    540672 | l.$$.dirty[1] & /*breadcrumb_separator*/
    16777216 && (_t = ol(s)), l.$$.dirty[0] & /*normalizedHierarchy, breadcrumbMode*/
    540672 | l.$$.dirty[1] & /*breadcrumb_separator*/
    16777216 && t(69, c = dl(s)), l.$$.dirty[0] & /*compactSelection, selectedValue*/
    98304 && t(18, o = r ? new Set(n) : null), l.$$.dirty[0] & /*compactSelection, checkedLeaves*/
    327680 | l.$$.dirty[2] & /*membersByFolder*/
    2 && t(33, g = r ? wn(Ne, o) : null), l.$$.dirty[0] & /*compactSelection, checkedLeaves, selectedValue*/
    360448 && t(28, p = r && o.size > 5 ? [] : n), l.$$.dirty[0] & /*folderValues*/
    2048 && t(32, _ = Ge.size > 0), l.$$.dirty[0] & /*searchQuery*/
    1024 && t(68, u = ne.trim().toLowerCase()), l.$$.dirty[2] & /*searchTerm*/
    64 && t(17, f = u.length > 0), l.$$.dirty[0] & /*searchMode*/
    131072 | l.$$.dirty[2] & /*flatItems, searchTerm*/
    192 && t(13, v = f ? Fn(c, u) : []), l.$$.dirty[0] & /*elem_id*/
    1 && t(31, E = b ? `${b}-panel` : `${sl}-panel`), l.$$.dirty[1] & /*height*/
    4194304 && t(67, M = Number(V)), l.$$.dirty[2] & /*heightRows*/
    32 && t(65, D = M === 0), l.$$.dirty[2] & /*autoPanelHeight, heightRows*/
    40 && t(66, I = D ? 0 : Math.max(10, M || 10)), l.$$.dirty[2] & /*panelRows*/
    16 && t(64, L = I * Ue + Te), l.$$.dirty[0] & /*compactSelection*/
    65536 | l.$$.dirty[1] & /*container, elem_classes*/
    68157440 | l.$$.dirty[2] & /*focused*/
    1 && t(30, X = [
      "hierarchy-selector",
      r ? "hierarchy-selector-compact" : "",
      nt ? "hierarchy-selector-container" : "",
      Ve ? "hierarchy-selector-focused" : "",
      ...Array.isArray(h) ? h : []
    ].filter(Boolean).join(" ")), l.$$.dirty[1] & /*scale, min_width*/
    402653184 && t(29, q = [
      qe !== null ? `flex-grow:${qe};` : "",
      Oe !== void 0 ? `min-width:${Oe}px;` : ""
    ].join("")), l.$$.dirty[0] & /*open, selectedValue, searchQuery, expanded, normalizedHierarchy, searchResults*/
    59136 | l.$$.dirty[2] & /*autoPanelHeight, panelHeight*/
    12 && Be && (n || ne || we || s || v || D || L) && Je().then(ge);
  }, [
    b,
    G,
    C,
    O,
    De,
    ut,
    dt,
    re,
    Be,
    we,
    ne,
    Ge,
    me,
    v,
    s,
    n,
    r,
    f,
    o,
    a,
    Me,
    Ce,
    ye,
    Le,
    ze,
    Se,
    Ee,
    gt,
    p,
    q,
    X,
    E,
    _,
    g,
    al,
    _l,
    bt,
    pt,
    Ke,
    it,
    ml,
    gl,
    bl,
    pl,
    kl,
    vl,
    yt,
    yl,
    wt,
    wl,
    N,
    h,
    S,
    V,
    B,
    W,
    m,
    nt,
    qe,
    Oe,
    z,
    Sl,
    Ve,
    Ne,
    L,
    D,
    I,
    M,
    u,
    c,
    Fl,
    Il,
    Ml,
    Ll,
    Bl,
    Vl,
    Hl,
    Dl,
    Cl,
    zl,
    El,
    Nl,
    Pl
  ];
}
class Bn extends $l {
  constructor(e) {
    super(), rn(
      this,
      e,
      Ln,
      kn,
      an,
      {
        elem_id: 0,
        elem_classes: 51,
        visible: 1,
        value: 50,
        hierarchy: 52,
        height: 53,
        display_mode: 54,
        breadcrumb_separator: 55,
        sort_hierarchy: 56,
        search_empty_label: 2,
        show_placeholder: 3,
        label: 4,
        info: 5,
        show_label: 6,
        container: 57,
        scale: 58,
        min_width: 59,
        interactive: 7,
        gradio: 60,
        get_value: 61
      },
      null,
      [-1, -1, -1, -1]
    );
  }
  get elem_id() {
    return this.$$.ctx[0];
  }
  set elem_id(e) {
    this.$$set({ elem_id: e }), Q();
  }
  get elem_classes() {
    return this.$$.ctx[51];
  }
  set elem_classes(e) {
    this.$$set({ elem_classes: e }), Q();
  }
  get visible() {
    return this.$$.ctx[1];
  }
  set visible(e) {
    this.$$set({ visible: e }), Q();
  }
  get value() {
    return this.$$.ctx[50];
  }
  set value(e) {
    this.$$set({ value: e }), Q();
  }
  get hierarchy() {
    return this.$$.ctx[52];
  }
  set hierarchy(e) {
    this.$$set({ hierarchy: e }), Q();
  }
  get height() {
    return this.$$.ctx[53];
  }
  set height(e) {
    this.$$set({ height: e }), Q();
  }
  get display_mode() {
    return this.$$.ctx[54];
  }
  set display_mode(e) {
    this.$$set({ display_mode: e }), Q();
  }
  get breadcrumb_separator() {
    return this.$$.ctx[55];
  }
  set breadcrumb_separator(e) {
    this.$$set({ breadcrumb_separator: e }), Q();
  }
  get sort_hierarchy() {
    return this.$$.ctx[56];
  }
  set sort_hierarchy(e) {
    this.$$set({ sort_hierarchy: e }), Q();
  }
  get search_empty_label() {
    return this.$$.ctx[2];
  }
  set search_empty_label(e) {
    this.$$set({ search_empty_label: e }), Q();
  }
  get show_placeholder() {
    return this.$$.ctx[3];
  }
  set show_placeholder(e) {
    this.$$set({ show_placeholder: e }), Q();
  }
  get label() {
    return this.$$.ctx[4];
  }
  set label(e) {
    this.$$set({ label: e }), Q();
  }
  get info() {
    return this.$$.ctx[5];
  }
  set info(e) {
    this.$$set({ info: e }), Q();
  }
  get show_label() {
    return this.$$.ctx[6];
  }
  set show_label(e) {
    this.$$set({ show_label: e }), Q();
  }
  get container() {
    return this.$$.ctx[57];
  }
  set container(e) {
    this.$$set({ container: e }), Q();
  }
  get scale() {
    return this.$$.ctx[58];
  }
  set scale(e) {
    this.$$set({ scale: e }), Q();
  }
  get min_width() {
    return this.$$.ctx[59];
  }
  set min_width(e) {
    this.$$set({ min_width: e }), Q();
  }
  get interactive() {
    return this.$$.ctx[7];
  }
  set interactive(e) {
    this.$$set({ interactive: e }), Q();
  }
  get gradio() {
    return this.$$.ctx[60];
  }
  set gradio(e) {
    this.$$set({ gradio: e }), Q();
  }
  get get_value() {
    return this.$$.ctx[61];
  }
}
export {
  Bn as default
};
