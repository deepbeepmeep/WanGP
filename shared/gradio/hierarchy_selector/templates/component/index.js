const {
  SvelteComponent: Ul,
  append: Mt,
  attr: he,
  bubble: Xl,
  detach: Yl,
  element: Pt,
  flush: ut,
  init: $l,
  insert: xl,
  listen: Ht,
  noop: Bt,
  run_all: en,
  safe_not_equal: tn,
  stop_propagation: Lt,
  text: ln
} = window.__gradio__svelte__internal;
function nn(l) {
  let e, t, n, i, o, f, a;
  return {
    c() {
      e = Pt("span"), t = Pt("button"), n = ln("i"), he(t, "type", "button"), he(t, "class", "wangp-context-tool wangp-context-tool-info"), he(
        t,
        "data-wangp-model-info-open",
        /*popup*/
        l[0]
      ), he(t, "aria-label", i = `About ${/*name*/
      l[1]}`), he(t, "title", o = `About ${/*name*/
      l[1]}`), he(e, "class", "item-help svelte-1dlwb7a");
    },
    m(r, c) {
      xl(r, e, c), Mt(e, t), Mt(t, n), f || (a = [
        Ht(t, "keydown", Lt(
          /*keydown_handler*/
          l[4]
        )),
        Ht(t, "click", Lt(
          /*showHelp*/
          l[2]
        ))
      ], f = !0);
    },
    p(r, [c]) {
      c & /*popup*/
      1 && he(
        t,
        "data-wangp-model-info-open",
        /*popup*/
        r[0]
      ), c & /*name*/
      2 && i !== (i = `About ${/*name*/
      r[1]}`) && he(t, "aria-label", i), c & /*name*/
      2 && o !== (o = `About ${/*name*/
      r[1]}`) && he(t, "title", o);
    },
    i: Bt,
    o: Bt,
    d(r) {
      r && Yl(e), f = !1, en(a);
    }
  };
}
function rn(l, e, t) {
  let { popup: n } = e, { name: i } = e, { closePanel: o } = e;
  function f(r) {
    o(), window.wangpModelInfo.open(r.currentTarget);
  }
  function a(r) {
    Xl.call(this, l, r);
  }
  return l.$$set = (r) => {
    "popup" in r && t(0, n = r.popup), "name" in r && t(1, i = r.name), "closePanel" in r && t(3, o = r.closePanel);
  }, [n, i, f, o, a];
}
class lt extends Ul {
  constructor(e) {
    super(), $l(this, e, rn, nn, tn, { popup: 0, name: 1, closePanel: 3 });
  }
  get popup() {
    return this.$$.ctx[0];
  }
  set popup(e) {
    this.$$set({ popup: e }), ut();
  }
  get name() {
    return this.$$.ctx[1];
  }
  set name(e) {
    this.$$set({ name: e }), ut();
  }
  get closePanel() {
    return this.$$.ctx[3];
  }
  set closePanel(e) {
    this.$$set({ closePanel: e }), ut();
  }
}
const {
  SvelteComponent: sn,
  append: O,
  attr: k,
  check_outros: $e,
  create_component: ol,
  destroy_component: al,
  detach: ne,
  element: de,
  empty: cl,
  ensure_array_like: Je,
  flush: Y,
  group_outros: xe,
  init: on,
  insert: ie,
  listen: Ce,
  mount_component: ul,
  noop: an,
  outro_and_destroy_block: Ct,
  run_all: dt,
  safe_not_equal: cn,
  set_data: fl,
  set_style: et,
  space: se,
  stop_propagation: Dt,
  svg_element: oe,
  text: hl,
  toggle_class: R,
  transition_in: ae,
  transition_out: ge,
  update_keyed_each: Vt
} = window.__gradio__svelte__internal;
function Et(l, e, t) {
  const n = l.slice();
  n[19] = e[t];
  const i = (
    /*value*/
    n[5].includes(
      /*valueForItem*/
      n[11](
        /*item*/
        n[19]
      )
    )
  );
  return n[20] = i, n;
}
function At(l, e, t) {
  const n = l.slice();
  n[23] = e[t];
  const i = dl(
    /*folder*/
    n[23]
  );
  n[24] = i;
  const o = (
    /*valueForFolder*/
    n[12](
      /*folder*/
      n[23]
    )
  );
  n[25] = o;
  const f = (
    /*folderValue*/
    n[25] !== "" && /*value*/
    n[5].includes(
      /*folderValue*/
      n[25]
    )
  );
  return n[20] = f, n;
}
function Nt(l) {
  let e, t, n, i;
  function o(r, c) {
    if (
      /*checkboxes*/
      r[7] && /*folderValue*/
      r[25] === ""
    ) return fn;
    if (
      /*checkboxes*/
      r[7]
    ) return un;
  }
  let f = o(l), a = f && f(l);
  return {
    c() {
      a && a.c(), e = se(), t = oe("svg"), n = oe("path"), i = oe("path"), k(n, "d", "M2.75 6.25h5.4l1.55 1.7h7.55c.55 0 1 .45 1 1v6.3c0 .55-.45 1-1 1H2.75c-.55 0-1-.45-1-1v-8c0-.55.45-1 1-1Z"), k(i, "d", "M2.25 7.95V5.6c0-.55.45-1 1-1h4.5l1.35 1.65"), k(t, "class", "hierarchy-icon hierarchy-folder-icon svelte-1hg3lp1"), k(t, "viewBox", "0 0 20 20"), k(t, "aria-hidden", "true");
    },
    m(r, c) {
      a && a.m(r, c), ie(r, e, c), ie(r, t, c), O(t, n), O(t, i);
    },
    p(r, c) {
      f === (f = o(r)) && a ? a.p(r, c) : (a && a.d(1), a = f && f(r), a && (a.c(), a.m(e.parentNode, e)));
    },
    d(r) {
      r && (ne(e), ne(t)), a && a.d(r);
    }
  };
}
function un(l) {
  let e, t, n, i, o, f, a, r, c;
  function p() {
    return (
      /*click_handler*/
      l[14](
        /*folder*/
        l[23]
      )
    );
  }
  return {
    c() {
      e = de("button"), t = oe("svg"), n = oe("path"), k(n, "d", "M3.5 8.3l3 3 6-6.6"), k(t, "viewBox", "0 0 16 16"), k(t, "aria-hidden", "true"), k(e, "type", "button"), k(e, "class", "hierarchy-check"), k(e, "aria-pressed", i = /*selected*/
      l[20]), k(e, "aria-disabled", o = /*covered*/
      l[6] && !/*selected*/
      l[20]), k(e, "aria-label", f = `Select all of ${be(
        /*folder*/
        l[23]
      )}`), k(e, "title", a = /*covered*/
      l[6] && !/*selected*/
      l[20] ? "Included by a selected folder" : `Select all of ${be(
        /*folder*/
        l[23]
      )}`), R(
        e,
        "hierarchy-check-on",
        /*selected*/
        l[20]
      ), R(
        e,
        "hierarchy-check-covered",
        /*covered*/
        l[6] && !/*selected*/
        l[20]
      );
    },
    m(g, h) {
      ie(g, e, h), O(e, t), O(t, n), r || (c = [
        Ce(e, "click", Dt(p)),
        Ce(e, "keydown", Dt(dn))
      ], r = !0);
    },
    p(g, h) {
      l = g, h & /*valueForFolder, folders, value*/
      4130 && i !== (i = /*selected*/
      l[20]) && k(e, "aria-pressed", i), h & /*covered, valueForFolder, folders, value*/
      4194 && o !== (o = /*covered*/
      l[6] && !/*selected*/
      l[20]) && k(e, "aria-disabled", o), h & /*folders*/
      2 && f !== (f = `Select all of ${be(
        /*folder*/
        l[23]
      )}`) && k(e, "aria-label", f), h & /*covered, valueForFolder, folders, value*/
      4194 && a !== (a = /*covered*/
      l[6] && !/*selected*/
      l[20] ? "Included by a selected folder" : `Select all of ${be(
        /*folder*/
        l[23]
      )}`) && k(e, "title", a), h & /*valueForFolder, folders, value*/
      4130 && R(
        e,
        "hierarchy-check-on",
        /*selected*/
        l[20]
      ), h & /*covered, valueForFolder, folders, value*/
      4194 && R(
        e,
        "hierarchy-check-covered",
        /*covered*/
        l[6] && !/*selected*/
        l[20]
      );
    },
    d(g) {
      g && ne(e), r = !1, dt(c);
    }
  };
}
function fn(l) {
  let e;
  return {
    c() {
      e = de("span");
    },
    m(t, n) {
      ie(t, e, n);
    },
    p: an,
    d(t) {
      t && ne(e);
    }
  };
}
function Tt(l) {
  let e, t;
  return e = new _l({
    props: {
      folders: (
        /*folder*/
        l[23].folders || []
      ),
      items: (
        /*folder*/
        l[23].items || []
      ),
      depth: (
        /*depth*/
        l[3] + 1
      ),
      expanded: (
        /*expanded*/
        l[4]
      ),
      value: (
        /*value*/
        l[5]
      ),
      covered: (
        /*covered*/
        l[6] || /*selected*/
        l[20]
      ),
      checkboxes: (
        /*checkboxes*/
        l[7]
      ),
      toggleItem: (
        /*toggleItem*/
        l[8]
      ),
      toggleFolder: (
        /*toggleFolder*/
        l[9]
      ),
      toggleFolderSelection: (
        /*toggleFolderSelection*/
        l[10]
      ),
      valueForItem: (
        /*valueForItem*/
        l[11]
      ),
      valueForFolder: (
        /*valueForFolder*/
        l[12]
      ),
      labelForItem: (
        /*labelForItem*/
        l[13]
      ),
      closePanel: (
        /*closePanel*/
        l[0]
      )
    }
  }), {
    c() {
      ol(e.$$.fragment);
    },
    m(n, i) {
      ul(e, n, i), t = !0;
    },
    p(n, i) {
      const o = {};
      i & /*folders*/
      2 && (o.folders = /*folder*/
      n[23].folders || []), i & /*folders*/
      2 && (o.items = /*folder*/
      n[23].items || []), i & /*depth*/
      8 && (o.depth = /*depth*/
      n[3] + 1), i & /*expanded*/
      16 && (o.expanded = /*expanded*/
      n[4]), i & /*value*/
      32 && (o.value = /*value*/
      n[5]), i & /*covered, valueForFolder, folders, value*/
      4194 && (o.covered = /*covered*/
      n[6] || /*selected*/
      n[20]), i & /*checkboxes*/
      128 && (o.checkboxes = /*checkboxes*/
      n[7]), i & /*toggleItem*/
      256 && (o.toggleItem = /*toggleItem*/
      n[8]), i & /*toggleFolder*/
      512 && (o.toggleFolder = /*toggleFolder*/
      n[9]), i & /*toggleFolderSelection*/
      1024 && (o.toggleFolderSelection = /*toggleFolderSelection*/
      n[10]), i & /*valueForItem*/
      2048 && (o.valueForItem = /*valueForItem*/
      n[11]), i & /*valueForFolder*/
      4096 && (o.valueForFolder = /*valueForFolder*/
      n[12]), i & /*labelForItem*/
      8192 && (o.labelForItem = /*labelForItem*/
      n[13]), i & /*closePanel*/
      1 && (o.closePanel = /*closePanel*/
      n[0]), e.$set(o);
    },
    i(n) {
      t || (ae(e.$$.fragment, n), t = !0);
    },
    o(n) {
      ge(e.$$.fragment, n), t = !1;
    },
    d(n) {
      al(e, n);
    }
  };
}
function qt(l, e) {
  let t, n, i, o, f, a, r = be(
    /*folder*/
    e[23]
  ) + "", c, p, g, h, d = (
    /*expanded*/
    e[4].has(
      /*path*/
      e[24]
    )
  ), b, C, T, w, L = !/*folder*/
  e[23].section && Nt(e);
  function I() {
    return (
      /*click_handler_1*/
      e[15](
        /*path*/
        e[24]
      )
    );
  }
  function F(...u) {
    return (
      /*keydown_handler_1*/
      e[16](
        /*path*/
        e[24],
        ...u
      )
    );
  }
  let M = d && Tt(e);
  return {
    key: l,
    first: null,
    c() {
      t = de("div"), n = oe("svg"), i = oe("path"), o = se(), L && L.c(), f = se(), a = de("span"), c = hl(r), h = se(), M && M.c(), b = cl(), k(i, "d", "M6 4.5L10 8l-4 3.5"), k(n, "class", "hierarchy-twist svelte-1hg3lp1"), k(n, "viewBox", "0 0 16 16"), k(n, "aria-hidden", "true"), R(
        n,
        "hierarchy-twist-open",
        /*expanded*/
        e[4].has(
          /*path*/
          e[24]
        )
      ), k(a, "class", "hierarchy-name svelte-1hg3lp1"), k(t, "class", "hierarchy-row hierarchy-folder svelte-1hg3lp1"), k(t, "aria-expanded", p = /*expanded*/
      e[4].has(
        /*path*/
        e[24]
      )), k(t, "role", "button"), k(t, "tabindex", "0"), k(t, "title", g = be(
        /*folder*/
        e[23]
      )), R(
        t,
        "hierarchy-section",
        /*folder*/
        e[23].section
      ), R(
        t,
        "hierarchy-row-check",
        /*checkboxes*/
        e[7] && !/*folder*/
        e[23].section
      ), R(
        t,
        "hierarchy-folder-selected",
        /*selected*/
        e[20]
      ), et(t, "padding-left", `${/*depth*/
      e[3] * 18 + 6}px`), this.first = t;
    },
    m(u, v) {
      ie(u, t, v), O(t, n), O(n, i), O(t, o), L && L.m(t, null), O(t, f), O(t, a), O(a, c), ie(u, h, v), M && M.m(u, v), ie(u, b, v), C = !0, T || (w = [
        Ce(t, "click", I),
        Ce(t, "keydown", F)
      ], T = !0);
    },
    p(u, v) {
      e = u, (!C || v & /*expanded, folderPath, folders*/
      18) && R(
        n,
        "hierarchy-twist-open",
        /*expanded*/
        e[4].has(
          /*path*/
          e[24]
        )
      ), /*folder*/
      e[23].section ? L && (L.d(1), L = null) : L ? L.p(e, v) : (L = Nt(e), L.c(), L.m(t, f)), (!C || v & /*folders*/
      2) && r !== (r = be(
        /*folder*/
        e[23]
      ) + "") && fl(c, r), (!C || v & /*expanded, folders*/
      18 && p !== (p = /*expanded*/
      e[4].has(
        /*path*/
        e[24]
      ))) && k(t, "aria-expanded", p), (!C || v & /*folders*/
      2 && g !== (g = be(
        /*folder*/
        e[23]
      ))) && k(t, "title", g), (!C || v & /*folders*/
      2) && R(
        t,
        "hierarchy-section",
        /*folder*/
        e[23].section
      ), (!C || v & /*checkboxes, folders*/
      130) && R(
        t,
        "hierarchy-row-check",
        /*checkboxes*/
        e[7] && !/*folder*/
        e[23].section
      ), (!C || v & /*valueForFolder, folders, value*/
      4130) && R(
        t,
        "hierarchy-folder-selected",
        /*selected*/
        e[20]
      ), v & /*depth*/
      8 && et(t, "padding-left", `${/*depth*/
      e[3] * 18 + 6}px`), v & /*expanded, folders*/
      18 && (d = /*expanded*/
      e[4].has(
        /*path*/
        e[24]
      )), d ? M ? (M.p(e, v), v & /*expanded, folders*/
      18 && ae(M, 1)) : (M = Tt(e), M.c(), ae(M, 1), M.m(b.parentNode, b)) : M && (xe(), ge(M, 1, 1, () => {
        M = null;
      }), $e());
    },
    i(u) {
      C || (ae(M), C = !0);
    },
    o(u) {
      ge(M), C = !1;
    },
    d(u) {
      u && (ne(t), ne(h), ne(b)), L && L.d(), M && M.d(u), T = !1, dt(w);
    }
  };
}
function zt(l) {
  let e;
  return {
    c() {
      e = de("span"), e.innerHTML = '<svg viewBox="0 0 16 16"><path d="M3.5 8.3l3 3 6-6.6"></path></svg>', k(e, "class", "hierarchy-check"), k(e, "aria-hidden", "true"), R(
        e,
        "hierarchy-check-on",
        /*selected*/
        l[20]
      ), R(
        e,
        "hierarchy-check-covered",
        /*covered*/
        l[6] && !/*selected*/
        l[20]
      );
    },
    m(t, n) {
      ie(t, e, n);
    },
    p(t, n) {
      n & /*value, valueForItem, items*/
      2084 && R(
        e,
        "hierarchy-check-on",
        /*selected*/
        t[20]
      ), n & /*covered, value, valueForItem, items*/
      2148 && R(
        e,
        "hierarchy-check-covered",
        /*covered*/
        t[6] && !/*selected*/
        t[20]
      );
    },
    d(t) {
      t && ne(e);
    }
  };
}
function jt(l) {
  let e, t;
  return e = new lt({
    props: {
      popup: (
        /*item*/
        l[19].help_id
      ),
      name: (
        /*labelForItem*/
        l[13](
          /*item*/
          l[19]
        )
      ),
      closePanel: (
        /*closePanel*/
        l[0]
      )
    }
  }), {
    c() {
      ol(e.$$.fragment);
    },
    m(n, i) {
      ul(e, n, i), t = !0;
    },
    p(n, i) {
      const o = {};
      i & /*items*/
      4 && (o.popup = /*item*/
      n[19].help_id), i & /*labelForItem, items*/
      8196 && (o.name = /*labelForItem*/
      n[13](
        /*item*/
        n[19]
      )), i & /*closePanel*/
      1 && (o.closePanel = /*closePanel*/
      n[0]), e.$set(o);
    },
    i(n) {
      t || (ae(e.$$.fragment, n), t = !0);
    },
    o(n) {
      ge(e.$$.fragment, n), t = !1;
    },
    d(n) {
      al(e, n);
    }
  };
}
function Ot(l, e) {
  let t, n, i, o, f, a, r, c, p, g, h = (
    /*labelForItem*/
    e[13](
      /*item*/
      e[19]
    ) + ""
  ), d, b, C, T, w, L, I, F, M, u = (
    /*checkboxes*/
    e[7] && zt(e)
  ), v = (
    /*item*/
    e[19].help_id && jt(e)
  );
  function j() {
    return (
      /*click_handler_2*/
      e[17](
        /*item*/
        e[19]
      )
    );
  }
  function A(...S) {
    return (
      /*keydown_handler_2*/
      e[18](
        /*item*/
        e[19],
        ...S
      )
    );
  }
  return {
    key: l,
    first: null,
    c() {
      t = de("div"), n = de("span"), i = se(), u && u.c(), o = se(), f = oe("svg"), a = oe("path"), r = oe("path"), c = se(), p = de("span"), g = de("span"), d = hl(h), b = se(), v && v.c(), C = se(), k(n, "class", "hierarchy-twist-spacer svelte-1hg3lp1"), k(a, "d", "M5.25 2.75h6.05L15.75 7.2v10.05H5.25V2.75Z"), k(r, "d", "M11.25 2.95V7.3h4.3"), k(f, "class", "hierarchy-icon hierarchy-item-icon svelte-1hg3lp1"), k(f, "viewBox", "0 0 20 20"), k(f, "aria-hidden", "true"), k(p, "class", "hierarchy-name svelte-1hg3lp1"), k(t, "class", "hierarchy-row hierarchy-item svelte-1hg3lp1"), k(t, "title", T = /*covered*/
      e[6] && !/*selected*/
      e[20] ? "Included by a selected folder" : (
        /*labelForItem*/
        e[13](
          /*item*/
          e[19]
        )
      )), k(t, "role", "button"), k(t, "tabindex", "0"), k(t, "aria-pressed", w = /*selected*/
      e[20]), k(t, "aria-label", L = /*labelForItem*/
      e[13](
        /*item*/
        e[19]
      )), R(
        t,
        "hierarchy-row-check",
        /*checkboxes*/
        e[7]
      ), R(
        t,
        "hierarchy-item-selected",
        /*selected*/
        e[20]
      ), R(
        t,
        "hierarchy-item-covered",
        /*covered*/
        e[6] && !/*selected*/
        e[20]
      ), et(t, "padding-left", `${/*depth*/
      e[3] * 18 + 6}px`), this.first = t;
    },
    m(S, _) {
      ie(S, t, _), O(t, n), O(t, i), u && u.m(t, null), O(t, o), O(t, f), O(f, a), O(f, r), O(t, c), O(t, p), O(p, g), O(g, d), O(p, b), v && v.m(p, null), O(t, C), I = !0, F || (M = [
        Ce(t, "click", j),
        Ce(t, "keydown", A)
      ], F = !0);
    },
    p(S, _) {
      e = S, /*checkboxes*/
      e[7] ? u ? u.p(e, _) : (u = zt(e), u.c(), u.m(t, o)) : u && (u.d(1), u = null), (!I || _ & /*labelForItem, items*/
      8196) && h !== (h = /*labelForItem*/
      e[13](
        /*item*/
        e[19]
      ) + "") && fl(d, h), /*item*/
      e[19].help_id ? v ? (v.p(e, _), _ & /*items*/
      4 && ae(v, 1)) : (v = jt(e), v.c(), ae(v, 1), v.m(p, null)) : v && (xe(), ge(v, 1, 1, () => {
        v = null;
      }), $e()), (!I || _ & /*covered, value, valueForItem, items, labelForItem*/
      10340 && T !== (T = /*covered*/
      e[6] && !/*selected*/
      e[20] ? "Included by a selected folder" : (
        /*labelForItem*/
        e[13](
          /*item*/
          e[19]
        )
      ))) && k(t, "title", T), (!I || _ & /*value, valueForItem, items*/
      2084 && w !== (w = /*selected*/
      e[20])) && k(t, "aria-pressed", w), (!I || _ & /*labelForItem, items*/
      8196 && L !== (L = /*labelForItem*/
      e[13](
        /*item*/
        e[19]
      ))) && k(t, "aria-label", L), (!I || _ & /*checkboxes*/
      128) && R(
        t,
        "hierarchy-row-check",
        /*checkboxes*/
        e[7]
      ), (!I || _ & /*value, valueForItem, items*/
      2084) && R(
        t,
        "hierarchy-item-selected",
        /*selected*/
        e[20]
      ), (!I || _ & /*covered, value, valueForItem, items*/
      2148) && R(
        t,
        "hierarchy-item-covered",
        /*covered*/
        e[6] && !/*selected*/
        e[20]
      ), _ & /*depth*/
      8 && et(t, "padding-left", `${/*depth*/
      e[3] * 18 + 6}px`);
    },
    i(S) {
      I || (ae(v), I = !0);
    },
    o(S) {
      ge(v), I = !1;
    },
    d(S) {
      S && ne(t), u && u.d(), v && v.d(), F = !1, dt(M);
    }
  };
}
function hn(l) {
  let e = [], t = /* @__PURE__ */ new Map(), n, i = [], o = /* @__PURE__ */ new Map(), f, a, r = Je(
    /*folders*/
    l[1]
  );
  const c = (h) => dl(
    /*folder*/
    h[23]
  );
  for (let h = 0; h < r.length; h += 1) {
    let d = At(l, r, h), b = c(d);
    t.set(b, e[h] = qt(b, d));
  }
  let p = Je(
    /*items*/
    l[2]
  );
  const g = (h) => (
    /*valueForItem*/
    h[11](
      /*item*/
      h[19]
    )
  );
  for (let h = 0; h < p.length; h += 1) {
    let d = Et(l, p, h), b = g(d);
    o.set(b, i[h] = Ot(b, d));
  }
  return {
    c() {
      for (let h = 0; h < e.length; h += 1)
        e[h].c();
      n = se();
      for (let h = 0; h < i.length; h += 1)
        i[h].c();
      f = cl();
    },
    m(h, d) {
      for (let b = 0; b < e.length; b += 1)
        e[b] && e[b].m(h, d);
      ie(h, n, d);
      for (let b = 0; b < i.length; b += 1)
        i[b] && i[b].m(h, d);
      ie(h, f, d), a = !0;
    },
    p(h, [d]) {
      d & /*folders, depth, expanded, value, covered, valueForFolder, checkboxes, toggleItem, toggleFolder, toggleFolderSelection, valueForItem, labelForItem, closePanel, folderPath, folderLabel*/
      16379 && (r = Je(
        /*folders*/
        h[1]
      ), xe(), e = Vt(e, d, c, 1, h, r, t, n.parentNode, Ct, qt, n, At), $e()), d & /*covered, value, valueForItem, items, labelForItem, checkboxes, depth, toggleItem, closePanel*/
      10733 && (p = Je(
        /*items*/
        h[2]
      ), xe(), i = Vt(i, d, g, 1, h, p, o, f.parentNode, Ct, Ot, f, Et), $e());
    },
    i(h) {
      if (!a) {
        for (let d = 0; d < r.length; d += 1)
          ae(e[d]);
        for (let d = 0; d < p.length; d += 1)
          ae(i[d]);
        a = !0;
      }
    },
    o(h) {
      for (let d = 0; d < e.length; d += 1)
        ge(e[d]);
      for (let d = 0; d < i.length; d += 1)
        ge(i[d]);
      a = !1;
    },
    d(h) {
      h && (ne(n), ne(f));
      for (let d = 0; d < e.length; d += 1)
        e[d].d(h);
      for (let d = 0; d < i.length; d += 1)
        i[d].d(h);
    }
  };
}
function be(l) {
  return String(l.name || l.path || "");
}
function dl(l) {
  return String(l.path || l.name || "");
}
const dn = () => {
};
function _n(l, e, t) {
  let { closePanel: n } = e, { folders: i = [] } = e, { items: o = [] } = e, { depth: f = 0 } = e, { expanded: a } = e, { value: r } = e, { covered: c = !1 } = e, { checkboxes: p = !1 } = e, { toggleItem: g } = e, { toggleFolder: h } = e, { toggleFolderSelection: d } = e, { valueForItem: b } = e, { valueForFolder: C } = e, { labelForItem: T } = e;
  const w = (u) => d(u, c), L = (u) => h(u), I = (u, v) => {
    (v.key === "Enter" || v.key === " ") && (v.preventDefault(), h(u));
  }, F = (u) => g(u, c), M = (u, v) => {
    (v.key === "Enter" || v.key === " ") && (v.preventDefault(), g(u, c));
  };
  return l.$$set = (u) => {
    "closePanel" in u && t(0, n = u.closePanel), "folders" in u && t(1, i = u.folders), "items" in u && t(2, o = u.items), "depth" in u && t(3, f = u.depth), "expanded" in u && t(4, a = u.expanded), "value" in u && t(5, r = u.value), "covered" in u && t(6, c = u.covered), "checkboxes" in u && t(7, p = u.checkboxes), "toggleItem" in u && t(8, g = u.toggleItem), "toggleFolder" in u && t(9, h = u.toggleFolder), "toggleFolderSelection" in u && t(10, d = u.toggleFolderSelection), "valueForItem" in u && t(11, b = u.valueForItem), "valueForFolder" in u && t(12, C = u.valueForFolder), "labelForItem" in u && t(13, T = u.labelForItem);
  }, [
    n,
    i,
    o,
    f,
    a,
    r,
    c,
    p,
    g,
    h,
    d,
    b,
    C,
    T,
    w,
    L,
    I,
    F,
    M
  ];
}
class _l extends sn {
  constructor(e) {
    super(), on(this, e, _n, hn, cn, {
      closePanel: 0,
      folders: 1,
      items: 2,
      depth: 3,
      expanded: 4,
      value: 5,
      covered: 6,
      checkboxes: 7,
      toggleItem: 8,
      toggleFolder: 9,
      toggleFolderSelection: 10,
      valueForItem: 11,
      valueForFolder: 12,
      labelForItem: 13
    });
  }
  get closePanel() {
    return this.$$.ctx[0];
  }
  set closePanel(e) {
    this.$$set({ closePanel: e }), Y();
  }
  get folders() {
    return this.$$.ctx[1];
  }
  set folders(e) {
    this.$$set({ folders: e }), Y();
  }
  get items() {
    return this.$$.ctx[2];
  }
  set items(e) {
    this.$$set({ items: e }), Y();
  }
  get depth() {
    return this.$$.ctx[3];
  }
  set depth(e) {
    this.$$set({ depth: e }), Y();
  }
  get expanded() {
    return this.$$.ctx[4];
  }
  set expanded(e) {
    this.$$set({ expanded: e }), Y();
  }
  get value() {
    return this.$$.ctx[5];
  }
  set value(e) {
    this.$$set({ value: e }), Y();
  }
  get covered() {
    return this.$$.ctx[6];
  }
  set covered(e) {
    this.$$set({ covered: e }), Y();
  }
  get checkboxes() {
    return this.$$.ctx[7];
  }
  set checkboxes(e) {
    this.$$set({ checkboxes: e }), Y();
  }
  get toggleItem() {
    return this.$$.ctx[8];
  }
  set toggleItem(e) {
    this.$$set({ toggleItem: e }), Y();
  }
  get toggleFolder() {
    return this.$$.ctx[9];
  }
  set toggleFolder(e) {
    this.$$set({ toggleFolder: e }), Y();
  }
  get toggleFolderSelection() {
    return this.$$.ctx[10];
  }
  set toggleFolderSelection(e) {
    this.$$set({ toggleFolderSelection: e }), Y();
  }
  get valueForItem() {
    return this.$$.ctx[11];
  }
  set valueForItem(e) {
    this.$$set({ valueForItem: e }), Y();
  }
  get valueForFolder() {
    return this.$$.ctx[12];
  }
  set valueForFolder(e) {
    this.$$set({ valueForFolder: e }), Y();
  }
  get labelForItem() {
    return this.$$.ctx[13];
  }
  set labelForItem(e) {
    this.$$set({ labelForItem: e }), Y();
  }
}
const {
  SvelteComponent: mn,
  action_destroyer: pn,
  append: B,
  attr: m,
  binding_callbacks: Ne,
  check_outros: ce,
  create_component: nt,
  destroy_component: it,
  destroy_each: bn,
  detach: G,
  element: Z,
  empty: _t,
  ensure_array_like: tt,
  flush: Q,
  globals: gn,
  group_outros: ue,
  init: vn,
  insert: K,
  listen: U,
  mount_component: rt,
  noop: ht,
  null_to_empty: Rt,
  outro_and_destroy_block: kn,
  run_all: mt,
  safe_not_equal: yn,
  set_data: Me,
  set_input_value: Zt,
  space: X,
  stop_propagation: pt,
  svg_element: Se,
  text: _e,
  toggle_class: J,
  transition_in: D,
  transition_out: z,
  update_keyed_each: wn
} = window.__gradio__svelte__internal, { Boolean: Fn } = gn, { onDestroy: In, onMount: Sn, tick: Ue } = window.__gradio__svelte__internal;
function Gt(l, e, t) {
  const n = l.slice();
  n[93] = e[t];
  const i = (
    /*selectedValue*/
    n[14].includes(
      /*item*/
      n[93].search_folder ? Ie(
        /*item*/
        n[93]
      ) : Fe(
        /*item*/
        n[93]
      )
    )
  );
  n[94] = i;
  const o = gl(
    /*item*/
    n[93],
    /*selectedValue*/
    n[14]
  );
  return n[95] = o, n;
}
function Kt(l, e, t) {
  const n = l.slice();
  return n[94] = e[t], n[99] = t, n;
}
function Qt(l) {
  let e, t, n, i, o, f, a, r, c, p, g, h, d, b, C, T, w, L, I, F = (
    /*show_label*/
    l[6] && /*label*/
    l[4] && Wt(l)
  ), M = tt(
    /*selectedValue*/
    l[14]
  ), u = [];
  for (let _ = 0; _ < M.length; _ += 1)
    u[_] = Xt(Kt(l, M, _));
  const v = (_) => z(u[_], 1, 1, () => {
    u[_] = null;
  });
  let j = (
    /*selectedValue*/
    l[14].length > 0 && Yt(l)
  ), A = (
    /*open*/
    l[8] && $t(l)
  ), S = (
    /*info*/
    l[5] && il(l)
  );
  return {
    c() {
      e = Z("div"), t = Z("div"), F && F.c(), n = X(), i = Z("div"), o = Z("div");
      for (let _ = 0; _ < u.length; _ += 1)
        u[_].c();
      f = X(), a = Z("input"), g = X(), j && j.c(), b = X(), A && A.c(), C = X(), S && S.c(), m(a, "class", "hierarchy-selector-search-input svelte-8x1vbd"), m(a, "type", "text"), m(a, "autocomplete", "off"), m(a, "spellcheck", "false"), a.disabled = r = !/*interactive*/
      l[7], m(a, "tabindex", c = /*interactive*/
      l[7] ? 0 : -1), m(a, "placeholder", p = /*show_placeholder*/
      l[3] && /*selectedValue*/
      l[14].length === 0 ? (
        /*label*/
        l[4]
      ) : ""), m(
        a,
        "aria-label",
        /*label*/
        l[4]
      ), m(o, "class", "hierarchy-selector-chips svelte-8x1vbd"), m(i, "class", "hierarchy-selector-input svelte-8x1vbd"), m(i, "role", "combobox"), m(i, "tabindex", h = /*interactive*/
      l[7] ? 0 : -1), m(i, "aria-haspopup", "tree"), m(i, "aria-expanded", d = /*open*/
      l[8] ? "true" : "false"), m(
        i,
        "aria-controls",
        /*panelId*/
        l[28]
      ), J(i, "hierarchy-selector-disabled", !/*interactive*/
      l[7]), m(t, "class", "hierarchy-selector-field svelte-8x1vbd"), m(
        e,
        "id",
        /*elem_id*/
        l[0]
      ), m(e, "class", T = Rt(
        /*classes*/
        l[27]
      ) + " svelte-8x1vbd"), m(
        e,
        "style",
        /*style*/
        l[26]
      );
    },
    m(_, H) {
      K(_, e, H), B(e, t), F && F.m(t, null), B(t, n), B(t, i), B(i, o);
      for (let q = 0; q < u.length; q += 1)
        u[q] && u[q].m(o, null);
      B(o, f), B(o, a), l[70](a), Zt(
        a,
        /*searchQuery*/
        l[10]
      ), B(i, g), j && j.m(i, null), l[72](i), B(t, b), A && A.m(t, null), B(e, C), S && S.m(e, null), l[77](e), w = !0, L || (I = [
        U(
          a,
          "input",
          /*input_input_handler*/
          l[71]
        ),
        U(
          a,
          "focus",
          /*onSearchFocus*/
          l[39]
        ),
        U(
          a,
          "input",
          /*onSearchInput*/
          l[40]
        ),
        U(a, "keydown", pt(
          /*onInputKeydown*/
          l[45]
        )),
        U(
          i,
          "mousedown",
          /*onInputPointerDown*/
          l[41]
        ),
        U(
          i,
          "keydown",
          /*onInputKeydown*/
          l[45]
        )
      ], L = !0);
    },
    p(_, H) {
      if (/*show_label*/
      _[6] && /*label*/
      _[4] ? F ? F.p(_, H) : (F = Wt(_), F.c(), F.m(t, n)) : F && (F.d(1), F = null), H[0] & /*interactive, draggedIndex, dragOverIndex, itemHelp, selectedValue, folderValues*/
      29378688 | H[1] & /*onDragStart, onDragEnd, onDrop, removeValue, displayValue, closePanel*/
      14481) {
        M = tt(
          /*selectedValue*/
          _[14]
        );
        let q;
        for (q = 0; q < M.length; q += 1) {
          const De = Kt(_, M, q);
          u[q] ? (u[q].p(De, H), D(u[q], 1)) : (u[q] = Xt(De), u[q].c(), D(u[q], 1), u[q].m(o, f));
        }
        for (ue(), q = M.length; q < u.length; q += 1)
          v(q);
        ce();
      }
      (!w || H[0] & /*interactive*/
      128 && r !== (r = !/*interactive*/
      _[7])) && (a.disabled = r), (!w || H[0] & /*interactive*/
      128 && c !== (c = /*interactive*/
      _[7] ? 0 : -1)) && m(a, "tabindex", c), (!w || H[0] & /*show_placeholder, selectedValue, label*/
      16408 && p !== (p = /*show_placeholder*/
      _[3] && /*selectedValue*/
      _[14].length === 0 ? (
        /*label*/
        _[4]
      ) : "")) && m(a, "placeholder", p), (!w || H[0] & /*label*/
      16) && m(
        a,
        "aria-label",
        /*label*/
        _[4]
      ), H[0] & /*searchQuery*/
      1024 && a.value !== /*searchQuery*/
      _[10] && Zt(
        a,
        /*searchQuery*/
        _[10]
      ), /*selectedValue*/
      _[14].length > 0 ? j ? j.p(_, H) : (j = Yt(_), j.c(), j.m(i, null)) : j && (j.d(1), j = null), (!w || H[0] & /*interactive*/
      128 && h !== (h = /*interactive*/
      _[7] ? 0 : -1)) && m(i, "tabindex", h), (!w || H[0] & /*open*/
      256 && d !== (d = /*open*/
      _[8] ? "true" : "false")) && m(i, "aria-expanded", d), (!w || H[0] & /*panelId*/
      268435456) && m(
        i,
        "aria-controls",
        /*panelId*/
        _[28]
      ), (!w || H[0] & /*interactive*/
      128) && J(i, "hierarchy-selector-disabled", !/*interactive*/
      _[7]), /*open*/
      _[8] ? A ? (A.p(_, H), H[0] & /*open*/
      256 && D(A, 1)) : (A = $t(_), A.c(), D(A, 1), A.m(t, null)) : A && (ue(), z(A, 1, 1, () => {
        A = null;
      }), ce()), /*info*/
      _[5] ? S ? S.p(_, H) : (S = il(_), S.c(), S.m(e, null)) : S && (S.d(1), S = null), (!w || H[0] & /*elem_id*/
      1) && m(
        e,
        "id",
        /*elem_id*/
        _[0]
      ), (!w || H[0] & /*classes*/
      134217728 && T !== (T = Rt(
        /*classes*/
        _[27]
      ) + " svelte-8x1vbd")) && m(e, "class", T), (!w || H[0] & /*style*/
      67108864) && m(
        e,
        "style",
        /*style*/
        _[26]
      );
    },
    i(_) {
      if (!w) {
        for (let H = 0; H < M.length; H += 1)
          D(u[H]);
        D(A), w = !0;
      }
    },
    o(_) {
      u = u.filter(Fn);
      for (let H = 0; H < u.length; H += 1)
        z(u[H]);
      z(A), w = !1;
    },
    d(_) {
      _ && G(e), F && F.d(), bn(u, _), l[70](null), j && j.d(), l[72](null), A && A.d(), S && S.d(), l[77](null), L = !1, mt(I);
    }
  };
}
function Wt(l) {
  let e, t;
  return {
    c() {
      e = Z("span"), t = _e(
        /*label*/
        l[4]
      ), m(e, "class", "hierarchy-selector-label svelte-8x1vbd"), m(e, "data-testid", "block-info");
    },
    m(n, i) {
      K(n, e, i), B(e, t);
    },
    p(n, i) {
      i[0] & /*label*/
      16 && Me(
        t,
        /*label*/
        n[4]
      );
    },
    d(n) {
      n && G(e);
    }
  };
}
function Jt(l) {
  let e, t;
  return {
    c() {
      e = Se("svg"), t = Se("path"), m(t, "d", "M2.75 6.25h5.4l1.55 1.7h7.55c.55 0 1 .45 1 1v6.3c0 .55-.45 1-1 1H2.75c-.55 0-1-.45-1-1v-8c0-.55.45-1 1-1Z"), m(e, "class", "hierarchy-selector-chip-folder svelte-8x1vbd"), m(e, "viewBox", "0 0 20 20"), m(e, "aria-hidden", "true");
    },
    m(n, i) {
      K(n, e, i), B(e, t);
    },
    d(n) {
      n && G(e);
    }
  };
}
function Ut(l) {
  let e, t;
  return e = new lt({
    props: {
      popup: (
        /*itemHelp*/
        l[24][
          /*selected*/
          l[94]
        ]
      ),
      name: (
        /*displayValue*/
        l[31](
          /*selected*/
          l[94]
        )
      ),
      closePanel: (
        /*closePanel*/
        l[38]
      )
    }
  }), {
    c() {
      nt(e.$$.fragment);
    },
    m(n, i) {
      rt(e, n, i), t = !0;
    },
    p(n, i) {
      const o = {};
      i[0] & /*itemHelp, selectedValue*/
      16793600 && (o.popup = /*itemHelp*/
      n[24][
        /*selected*/
        n[94]
      ]), i[0] & /*selectedValue*/
      16384 && (o.name = /*displayValue*/
      n[31](
        /*selected*/
        n[94]
      )), e.$set(o);
    },
    i(n) {
      t || (D(e.$$.fragment, n), t = !0);
    },
    o(n) {
      z(e.$$.fragment, n), t = !1;
    },
    d(n) {
      it(e, n);
    }
  };
}
function Xt(l) {
  let e, t = (
    /*folderValues*/
    l[11].has(
      /*selected*/
      l[94]
    )
  ), n, i, o = (
    /*displayValue*/
    l[31](
      /*selected*/
      l[94]
    ) + ""
  ), f, a, r, c, p, g, h, d = t && Jt(), b = (
    /*itemHelp*/
    l[24][
      /*selected*/
      l[94]
    ] && Ut(l)
  );
  function C() {
    return (
      /*click_handler*/
      l[65](
        /*index*/
        l[99]
      )
    );
  }
  function T(...I) {
    return (
      /*dragstart_handler*/
      l[66](
        /*index*/
        l[99],
        ...I
      )
    );
  }
  function w(...I) {
    return (
      /*dragover_handler*/
      l[67](
        /*index*/
        l[99],
        ...I
      )
    );
  }
  function L(...I) {
    return (
      /*drop_handler*/
      l[69](
        /*index*/
        l[99],
        ...I
      )
    );
  }
  return {
    c() {
      e = Z("span"), d && d.c(), n = X(), i = Z("span"), f = _e(o), a = X(), b && b.c(), r = X(), c = Z("button"), c.textContent = "x", m(i, "class", "hierarchy-selector-chip-text svelte-8x1vbd"), m(c, "type", "button"), m(c, "class", "hierarchy-selector-remove svelte-8x1vbd"), m(c, "aria-label", "Remove"), m(e, "class", "hierarchy-selector-chip svelte-8x1vbd"), m(e, "role", "listitem"), m(
        e,
        "draggable",
        /*interactive*/
        l[7]
      ), J(
        e,
        "hierarchy-selector-chip-dragging",
        /*draggedIndex*/
        l[22] === /*index*/
        l[99]
      ), J(
        e,
        "hierarchy-selector-chip-over",
        /*dragOverIndex*/
        l[23] === /*index*/
        l[99]
      );
    },
    m(I, F) {
      K(I, e, F), d && d.m(e, null), B(e, n), B(e, i), B(i, f), B(e, a), b && b.m(e, null), B(e, r), B(e, c), p = !0, g || (h = [
        U(c, "click", pt(C)),
        U(e, "dragstart", T),
        U(
          e,
          "dragend",
          /*onDragEnd*/
          l[43]
        ),
        U(e, "dragover", w),
        U(
          e,
          "dragleave",
          /*dragleave_handler*/
          l[68]
        ),
        U(e, "drop", L)
      ], g = !0);
    },
    p(I, F) {
      l = I, F[0] & /*folderValues, selectedValue*/
      18432 && (t = /*folderValues*/
      l[11].has(
        /*selected*/
        l[94]
      )), t ? d || (d = Jt(), d.c(), d.m(e, n)) : d && (d.d(1), d = null), (!p || F[0] & /*selectedValue*/
      16384) && o !== (o = /*displayValue*/
      l[31](
        /*selected*/
        l[94]
      ) + "") && Me(f, o), /*itemHelp*/
      l[24][
        /*selected*/
        l[94]
      ] ? b ? (b.p(l, F), F[0] & /*itemHelp, selectedValue*/
      16793600 && D(b, 1)) : (b = Ut(l), b.c(), D(b, 1), b.m(e, r)) : b && (ue(), z(b, 1, 1, () => {
        b = null;
      }), ce()), (!p || F[0] & /*interactive*/
      128) && m(
        e,
        "draggable",
        /*interactive*/
        l[7]
      ), (!p || F[0] & /*draggedIndex*/
      4194304) && J(
        e,
        "hierarchy-selector-chip-dragging",
        /*draggedIndex*/
        l[22] === /*index*/
        l[99]
      ), (!p || F[0] & /*dragOverIndex*/
      8388608) && J(
        e,
        "hierarchy-selector-chip-over",
        /*dragOverIndex*/
        l[23] === /*index*/
        l[99]
      );
    },
    i(I) {
      p || (D(b), p = !0);
    },
    o(I) {
      z(b), p = !1;
    },
    d(I) {
      I && G(e), d && d.d(), b && b.d(), g = !1, mt(h);
    }
  };
}
function Yt(l) {
  let e, t, n;
  return {
    c() {
      e = Z("button"), e.textContent = "x", m(e, "type", "button"), m(e, "class", "hierarchy-selector-clear svelte-8x1vbd"), m(e, "aria-label", "Clear selection");
    },
    m(i, o) {
      K(i, e, o), t || (n = U(e, "click", pt(
        /*clearValues*/
        l[36]
      )), t = !0);
    },
    p: ht,
    d(i) {
      i && G(e), t = !1, n();
    }
  };
}
function $t(l) {
  let e, t, n, i, o, f, a;
  const r = [Pn, Mn], c = [];
  function p(g, h) {
    return (
      /*searchMode*/
      g[15] ? 0 : 1
    );
  }
  return n = p(l), i = c[n] = r[n](l), {
    c() {
      e = Z("div"), t = Z("div"), i.c(), m(t, "class", "hierarchy-selector-panel-content svelte-8x1vbd"), m(
        e,
        "id",
        /*panelId*/
        l[28]
      ), m(e, "class", "hierarchy-selector-panel svelte-8x1vbd"), m(
        e,
        "style",
        /*panelStyle*/
        l[25]
      );
    },
    m(g, h) {
      K(g, e, h), B(e, t), c[n].m(t, null), l[75](t), l[76](e), o = !0, f || (a = pn(jn.call(null, e)), f = !0);
    },
    p(g, h) {
      let d = n;
      n = p(g), n === d ? c[n].p(g, h) : (ue(), z(c[d], 1, 1, () => {
        c[d] = null;
      }), ce(), i = c[n], i ? i.p(g, h) : (i = c[n] = r[n](g), i.c()), D(i, 1), i.m(t, null)), (!o || h[0] & /*panelId*/
      268435456) && m(
        e,
        "id",
        /*panelId*/
        g[28]
      ), (!o || h[0] & /*panelStyle*/
      33554432) && m(
        e,
        "style",
        /*panelStyle*/
        g[25]
      );
    },
    i(g) {
      o || (D(i), o = !0);
    },
    o(g) {
      z(i), o = !1;
    },
    d(g) {
      g && G(e), c[n].d(), l[75](null), l[76](null), f = !1, a();
    }
  };
}
function Mn(l) {
  let e, t;
  return e = new _l({
    props: {
      folders: (
        /*normalizedHierarchy*/
        l[13].folders || []
      ),
      items: (
        /*normalizedHierarchy*/
        l[13].items || []
      ),
      depth: 0,
      expanded: (
        /*expanded*/
        l[9]
      ),
      value: (
        /*selectedValue*/
        l[14]
      ),
      checkboxes: (
        /*checkboxes*/
        l[29]
      ),
      toggleItem: (
        /*toggleItem*/
        l[32]
      ),
      toggleFolder: (
        /*toggleFolder*/
        l[37]
      ),
      toggleFolderSelection: (
        /*toggleFolderSelection*/
        l[33]
      ),
      valueForItem: Fe,
      valueForFolder: Ie,
      labelForItem: x,
      closePanel: (
        /*closePanel*/
        l[38]
      )
    }
  }), {
    c() {
      nt(e.$$.fragment);
    },
    m(n, i) {
      rt(e, n, i), t = !0;
    },
    p(n, i) {
      const o = {};
      i[0] & /*normalizedHierarchy*/
      8192 && (o.folders = /*normalizedHierarchy*/
      n[13].folders || []), i[0] & /*normalizedHierarchy*/
      8192 && (o.items = /*normalizedHierarchy*/
      n[13].items || []), i[0] & /*expanded*/
      512 && (o.expanded = /*expanded*/
      n[9]), i[0] & /*selectedValue*/
      16384 && (o.value = /*selectedValue*/
      n[14]), i[0] & /*checkboxes*/
      536870912 && (o.checkboxes = /*checkboxes*/
      n[29]), e.$set(o);
    },
    i(n) {
      t || (D(e.$$.fragment, n), t = !0);
    },
    o(n) {
      z(e.$$.fragment, n), t = !1;
    },
    d(n) {
      it(e, n);
    }
  };
}
function Pn(l) {
  let e, t, n, i;
  const o = [Bn, Hn], f = [];
  function a(r, c) {
    return (
      /*searchResults*/
      r[12].length ? 0 : 1
    );
  }
  return e = a(l), t = f[e] = o[e](l), {
    c() {
      t.c(), n = _t();
    },
    m(r, c) {
      f[e].m(r, c), K(r, n, c), i = !0;
    },
    p(r, c) {
      let p = e;
      e = a(r), e === p ? f[e].p(r, c) : (ue(), z(f[p], 1, 1, () => {
        f[p] = null;
      }), ce(), t = f[e], t ? t.p(r, c) : (t = f[e] = o[e](r), t.c()), D(t, 1), t.m(n.parentNode, n));
    },
    i(r) {
      i || (D(t), i = !0);
    },
    o(r) {
      z(t), i = !1;
    },
    d(r) {
      r && G(n), f[e].d(r);
    }
  };
}
function Hn(l) {
  let e, t;
  return {
    c() {
      e = Z("div"), t = _e(
        /*search_empty_label*/
        l[2]
      ), m(e, "class", "hierarchy-search-empty svelte-8x1vbd");
    },
    m(n, i) {
      K(n, e, i), B(e, t);
    },
    p(n, i) {
      i[0] & /*search_empty_label*/
      4 && Me(
        t,
        /*search_empty_label*/
        n[2]
      );
    },
    i: ht,
    o: ht,
    d(n) {
      n && G(e);
    }
  };
}
function Bn(l) {
  let e = [], t = /* @__PURE__ */ new Map(), n, i, o = tt(
    /*searchResults*/
    l[12]
  );
  const f = (a) => (
    /*item*/
    a[93].search_key
  );
  for (let a = 0; a < o.length; a += 1) {
    let r = Gt(l, o, a), c = f(r);
    t.set(c, e[a] = nl(c, r));
  }
  return {
    c() {
      for (let a = 0; a < e.length; a += 1)
        e[a].c();
      n = _t();
    },
    m(a, r) {
      for (let c = 0; c < e.length; c += 1)
        e[c] && e[c].m(a, r);
      K(a, n, r), i = !0;
    },
    p(a, r) {
      r[0] & /*searchResults, selectedValue, selectedLabelForItem, checkboxes, breadcrumbMode*/
      1610698752 | r[1] & /*toggleEntry, closePanel*/
      136 && (o = tt(
        /*searchResults*/
        a[12]
      ), ue(), e = wn(e, r, f, 1, a, o, t, n.parentNode, kn, nl, n, Gt), ce());
    },
    i(a) {
      if (!i) {
        for (let r = 0; r < o.length; r += 1)
          D(e[r]);
        i = !0;
      }
    },
    o(a) {
      for (let r = 0; r < e.length; r += 1)
        z(e[r]);
      i = !1;
    },
    d(a) {
      a && G(n);
      for (let r = 0; r < e.length; r += 1)
        e[r].d(a);
    }
  };
}
function xt(l) {
  let e;
  return {
    c() {
      e = Z("span"), e.innerHTML = '<svg viewBox="0 0 16 16"><path d="M3.5 8.3l3 3 6-6.6"></path></svg>', m(e, "class", "hierarchy-check"), m(e, "aria-hidden", "true"), J(
        e,
        "hierarchy-check-on",
        /*selected*/
        l[94]
      ), J(
        e,
        "hierarchy-check-covered",
        /*covered*/
        l[95] && !/*selected*/
        l[94]
      );
    },
    m(t, n) {
      K(t, e, n);
    },
    p(t, n) {
      n[0] & /*selectedValue, searchResults*/
      20480 && J(
        e,
        "hierarchy-check-on",
        /*selected*/
        t[94]
      ), n[0] & /*searchResults, selectedValue*/
      20480 && J(
        e,
        "hierarchy-check-covered",
        /*covered*/
        t[95] && !/*selected*/
        t[94]
      );
    },
    d(t) {
      t && G(e);
    }
  };
}
function Ln(l) {
  let e, t;
  return {
    c() {
      e = Se("path"), t = Se("path"), m(e, "d", "M5.25 2.75h6.05L15.75 7.2v10.05H5.25V2.75Z"), m(t, "d", "M11.25 2.95V7.3h4.3");
    },
    m(n, i) {
      K(n, e, i), K(n, t, i);
    },
    d(n) {
      n && (G(e), G(t));
    }
  };
}
function Cn(l) {
  let e, t;
  return {
    c() {
      e = Se("path"), t = Se("path"), m(e, "d", "M2.75 6.25h5.4l1.55 1.7h7.55c.55 0 1 .45 1 1v6.3c0 .55-.45 1-1 1H2.75c-.55 0-1-.45-1-1v-8c0-.55.45-1 1-1Z"), m(t, "d", "M2.25 7.95V5.6c0-.55.45-1 1-1h4.5l1.35 1.65");
    },
    m(n, i) {
      K(n, e, i), K(n, t, i);
    },
    d(n) {
      n && (G(e), G(t));
    }
  };
}
function Dn(l) {
  let e, t, n = x(
    /*item*/
    l[93]
  ) + "", i, o, f, a, r = (
    /*item*/
    l[93].help_id && el(l)
  ), c = (
    /*item*/
    l[93].search_path && tl(l)
  );
  return {
    c() {
      e = Z("span"), t = Z("span"), i = _e(n), o = X(), r && r.c(), f = X(), c && c.c(), m(t, "class", "hierarchy-search-name svelte-8x1vbd"), m(e, "class", "hierarchy-search-label svelte-8x1vbd");
    },
    m(p, g) {
      K(p, e, g), B(e, t), B(t, i), B(e, o), r && r.m(e, null), B(e, f), c && c.m(e, null), a = !0;
    },
    p(p, g) {
      (!a || g[0] & /*searchResults*/
      4096) && n !== (n = x(
        /*item*/
        p[93]
      ) + "") && Me(i, n), /*item*/
      p[93].help_id ? r ? (r.p(p, g), g[0] & /*searchResults*/
      4096 && D(r, 1)) : (r = el(p), r.c(), D(r, 1), r.m(e, f)) : r && (ue(), z(r, 1, 1, () => {
        r = null;
      }), ce()), /*item*/
      p[93].search_path ? c ? c.p(p, g) : (c = tl(p), c.c(), c.m(e, null)) : c && (c.d(1), c = null);
    },
    i(p) {
      a || (D(r), a = !0);
    },
    o(p) {
      z(r), a = !1;
    },
    d(p) {
      p && G(e), r && r.d(), c && c.d();
    }
  };
}
function Vn(l) {
  let e, t, n = (
    /*item*/
    l[93].search_display + ""
  ), i, o, f, a = (
    /*item*/
    l[93].help_id && ll(l)
  );
  return {
    c() {
      e = Z("span"), t = Z("span"), i = _e(n), o = X(), a && a.c(), m(e, "class", "hierarchy-search-label hierarchy-search-name svelte-8x1vbd");
    },
    m(r, c) {
      K(r, e, c), B(e, t), B(t, i), B(e, o), a && a.m(e, null), f = !0;
    },
    p(r, c) {
      (!f || c[0] & /*searchResults*/
      4096) && n !== (n = /*item*/
      r[93].search_display + "") && Me(i, n), /*item*/
      r[93].help_id ? a ? (a.p(r, c), c[0] & /*searchResults*/
      4096 && D(a, 1)) : (a = ll(r), a.c(), D(a, 1), a.m(e, null)) : a && (ue(), z(a, 1, 1, () => {
        a = null;
      }), ce());
    },
    i(r) {
      f || (D(a), f = !0);
    },
    o(r) {
      z(a), f = !1;
    },
    d(r) {
      r && G(e), a && a.d();
    }
  };
}
function el(l) {
  let e, t;
  return e = new lt({
    props: {
      popup: (
        /*item*/
        l[93].help_id
      ),
      name: x(
        /*item*/
        l[93]
      ),
      closePanel: (
        /*closePanel*/
        l[38]
      )
    }
  }), {
    c() {
      nt(e.$$.fragment);
    },
    m(n, i) {
      rt(e, n, i), t = !0;
    },
    p(n, i) {
      const o = {};
      i[0] & /*searchResults*/
      4096 && (o.popup = /*item*/
      n[93].help_id), i[0] & /*searchResults*/
      4096 && (o.name = x(
        /*item*/
        n[93]
      )), e.$set(o);
    },
    i(n) {
      t || (D(e.$$.fragment, n), t = !0);
    },
    o(n) {
      z(e.$$.fragment, n), t = !1;
    },
    d(n) {
      it(e, n);
    }
  };
}
function tl(l) {
  let e, t, n = (
    /*item*/
    l[93].search_path + ""
  ), i, o;
  return {
    c() {
      e = Z("span"), t = _e("["), i = _e(n), o = _e("]"), m(e, "class", "hierarchy-search-path svelte-8x1vbd");
    },
    m(f, a) {
      K(f, e, a), B(e, t), B(e, i), B(e, o);
    },
    p(f, a) {
      a[0] & /*searchResults*/
      4096 && n !== (n = /*item*/
      f[93].search_path + "") && Me(i, n);
    },
    d(f) {
      f && G(e);
    }
  };
}
function ll(l) {
  let e, t;
  return e = new lt({
    props: {
      popup: (
        /*item*/
        l[93].help_id
      ),
      name: x(
        /*item*/
        l[93]
      ),
      closePanel: (
        /*closePanel*/
        l[38]
      )
    }
  }), {
    c() {
      nt(e.$$.fragment);
    },
    m(n, i) {
      rt(e, n, i), t = !0;
    },
    p(n, i) {
      const o = {};
      i[0] & /*searchResults*/
      4096 && (o.popup = /*item*/
      n[93].help_id), i[0] & /*searchResults*/
      4096 && (o.name = x(
        /*item*/
        n[93]
      )), e.$set(o);
    },
    i(n) {
      t || (D(e.$$.fragment, n), t = !0);
    },
    o(n) {
      z(e.$$.fragment, n), t = !1;
    },
    d(n) {
      it(e, n);
    }
  };
}
function nl(l, e) {
  let t, n, i, o, f, a, r, c, p, g, h, d, b, C, T, w = (
    /*checkboxes*/
    e[29] && xt(e)
  );
  function L(S, _) {
    return (
      /*item*/
      S[93].search_folder ? Cn : Ln
    );
  }
  let I = L(e), F = I(e);
  const M = [Vn, Dn], u = [];
  function v(S, _) {
    return (
      /*breadcrumbMode*/
      S[16] ? 0 : 1
    );
  }
  r = v(e), c = u[r] = M[r](e);
  function j() {
    return (
      /*click_handler_1*/
      e[73](
        /*item*/
        e[93],
        /*covered*/
        e[95]
      )
    );
  }
  function A(...S) {
    return (
      /*keydown_handler*/
      e[74](
        /*item*/
        e[93],
        /*covered*/
        e[95],
        ...S
      )
    );
  }
  return {
    key: l,
    first: null,
    c() {
      t = Z("div"), n = Z("span"), i = X(), w && w.c(), o = X(), f = Se("svg"), F.c(), a = X(), c.c(), p = X(), m(n, "class", "hierarchy-search-spacer svelte-8x1vbd"), m(f, "class", "hierarchy-search-icon svelte-8x1vbd"), m(f, "viewBox", "0 0 20 20"), m(f, "aria-hidden", "true"), m(t, "class", "hierarchy-search-row svelte-8x1vbd"), m(t, "title", g = /*covered*/
      e[95] && !/*selected*/
      e[94] ? "Included by a selected folder" : (
        /*item*/
        e[93].search_display || /*selectedLabelForItem*/
        e[30](
          /*item*/
          e[93]
        )
      )), m(t, "role", "button"), m(t, "tabindex", "0"), m(t, "aria-pressed", h = /*selected*/
      e[94]), m(t, "aria-label", d = /*item*/
      e[93].help_id ? (
        /*item*/
        e[93].search_display
      ) : void 0), J(
        t,
        "hierarchy-search-row-check",
        /*checkboxes*/
        e[29]
      ), J(
        t,
        "hierarchy-search-row-selected",
        /*selected*/
        e[94]
      ), J(
        t,
        "hierarchy-search-row-covered",
        /*covered*/
        e[95] && !/*selected*/
        e[94]
      ), this.first = t;
    },
    m(S, _) {
      K(S, t, _), B(t, n), B(t, i), w && w.m(t, null), B(t, o), B(t, f), F.m(f, null), B(t, a), u[r].m(t, null), B(t, p), b = !0, C || (T = [
        U(t, "click", j),
        U(t, "keydown", A)
      ], C = !0);
    },
    p(S, _) {
      e = S, /*checkboxes*/
      e[29] ? w ? w.p(e, _) : (w = xt(e), w.c(), w.m(t, o)) : w && (w.d(1), w = null), I !== (I = L(e)) && (F.d(1), F = I(e), F && (F.c(), F.m(f, null)));
      let H = r;
      r = v(e), r === H ? u[r].p(e, _) : (ue(), z(u[H], 1, 1, () => {
        u[H] = null;
      }), ce(), c = u[r], c ? c.p(e, _) : (c = u[r] = M[r](e), c.c()), D(c, 1), c.m(t, p)), (!b || _[0] & /*searchResults, selectedValue*/
      20480 && g !== (g = /*covered*/
      e[95] && !/*selected*/
      e[94] ? "Included by a selected folder" : (
        /*item*/
        e[93].search_display || /*selectedLabelForItem*/
        e[30](
          /*item*/
          e[93]
        )
      ))) && m(t, "title", g), (!b || _[0] & /*selectedValue, searchResults*/
      20480 && h !== (h = /*selected*/
      e[94])) && m(t, "aria-pressed", h), (!b || _[0] & /*searchResults*/
      4096 && d !== (d = /*item*/
      e[93].help_id ? (
        /*item*/
        e[93].search_display
      ) : void 0)) && m(t, "aria-label", d), (!b || _[0] & /*checkboxes*/
      536870912) && J(
        t,
        "hierarchy-search-row-check",
        /*checkboxes*/
        e[29]
      ), (!b || _[0] & /*selectedValue, searchResults*/
      20480) && J(
        t,
        "hierarchy-search-row-selected",
        /*selected*/
        e[94]
      ), (!b || _[0] & /*searchResults, selectedValue*/
      20480) && J(
        t,
        "hierarchy-search-row-covered",
        /*covered*/
        e[95] && !/*selected*/
        e[94]
      );
    },
    i(S) {
      b || (D(c), b = !0);
    },
    o(S) {
      z(c), b = !1;
    },
    d(S) {
      S && G(t), w && w.d(), F.d(), u[r].d(), C = !1, mt(T);
    }
  };
}
function il(l) {
  let e, t;
  return {
    c() {
      e = Z("div"), t = _e(
        /*info*/
        l[5]
      ), m(e, "class", "hierarchy-selector-info svelte-8x1vbd");
    },
    m(n, i) {
      K(n, e, i), B(e, t);
    },
    p(n, i) {
      i[0] & /*info*/
      32 && Me(
        t,
        /*info*/
        n[5]
      );
    },
    d(n) {
      n && G(e);
    }
  };
}
function En(l) {
  let e, t, n = (
    /*visible*/
    l[1] && Qt(l)
  );
  return {
    c() {
      n && n.c(), e = _t();
    },
    m(i, o) {
      n && n.m(i, o), K(i, e, o), t = !0;
    },
    p(i, o) {
      /*visible*/
      i[1] ? n ? (n.p(i, o), o[0] & /*visible*/
      2 && D(n, 1)) : (n = Qt(i), n.c(), D(n, 1), n.m(e.parentNode, e)) : n && (ue(), z(n, 1, 1, () => {
        n = null;
      }), ce());
    },
    i(i) {
      t || (D(n), t = !0);
    },
    o(i) {
      z(n), t = !1;
    },
    d(i) {
      i && G(e), n && n.d(i);
    }
  };
}
const Xe = 28, Te = 8, Ye = 6, qe = 8;
function ft(l) {
  return Array.isArray(l) ? l.map((e) => String(e)) : l == null || l === "" ? [] : [String(l)];
}
function An(l, e) {
  const t = {
    folders: (l == null ? void 0 : l.folders) || [],
    items: (l == null ? void 0 : l.items) || []
  };
  return e ? {
    folders: pl(t.folders),
    items: bl(t.items)
  } : ml(t);
}
function ml(l) {
  return {
    ...l,
    folders: (l.folders || []).map((e) => ml(e)),
    items: (l.items || []).map((e) => ({ ...e }))
  };
}
function pl(l) {
  return l.map((e) => ({
    ...e,
    folders: pl(e.folders || []),
    items: bl(e.items || [])
  })).sort((e, t) => ze(e).localeCompare(ze(t), void 0, { sensitivity: "base" }));
}
function bl(l) {
  return l.map((e) => ({ ...e })).sort((e, t) => x(e).localeCompare(x(t), void 0, { sensitivity: "base" }));
}
function ze(l) {
  return String(l.name || l.path || "");
}
function x(l) {
  return String(l.name || l.path || l.value || "");
}
function Fe(l) {
  return String(l.value || l.path || l.name || "");
}
function Ie(l) {
  return l.value === void 0 || l.value === null ? "" : String(l.value);
}
function Nn(l) {
  const e = {}, t = /* @__PURE__ */ new Set();
  function n(o, f) {
    e[o] || (e[o] = []), e[o].push(f);
  }
  function i(o, f) {
    for (const a of o.items || []) n(Fe(a), f);
    for (const a of o.folders || []) {
      const r = Ie(a);
      r && (n(r, f), t.add(r)), i(a, r ? [...f, r] : f);
    }
  }
  return i(l, []), {
    ancestorsByValue: e,
    folderValues: t
  };
}
function gl(l, e) {
  return l.search_ancestors.some((t) => e.includes(t));
}
function rl(l, e = "") {
  const t = String(l.path || "");
  if (t) return t;
  const n = ze(l);
  return e && n ? `${e}/${n}` : n;
}
function sl(l, e = "") {
  const t = String(l.path || "");
  if (t) return t;
  const n = x(l);
  return e && n ? `${e}/${n}` : n;
}
function Tn(l) {
  return String(l || "").split("/").map((e) => e.trim()).filter(Boolean);
}
function qn(l, e) {
  return l.map((t) => {
    const n = String(t.search_name || x(t)), i = String(t.search_path || ""), o = String(t.search_text || n), f = String(t.search_display || n);
    return {
      item: t,
      index: o.toLowerCase().indexOf(e),
      name: f,
      path: i
    };
  }).filter((t) => t.index > -1).sort((t, n) => t.index - n.index || t.name.localeCompare(n.name, void 0, { sensitivity: "base" }) || t.path.localeCompare(n.path, void 0, { sensitivity: "base" })).map((t) => t.item);
}
function zn(l) {
  return l.replace(/\\/g, "/").replace(/\.[^/.]+$/, "");
}
function jn(l) {
  return document.body.appendChild(l), {
    destroy() {
      l.remove();
    }
  };
}
function On(l, e, t) {
  let n, i, o, f, a, r, c, p, g, h, d, b, C, T, w, { elem_id: L = "" } = e, { elem_classes: I = [] } = e, { visible: F = !0 } = e, { value: M = [] } = e, { hierarchy: u = { folders: [], items: [] } } = e, { height: v = 10 } = e, { display_mode: j = "file" } = e, { breadcrumb_separator: A = " " } = e, { sort_hierarchy: S = !0 } = e, { search_empty_label: _ = "No matches" } = e, { show_placeholder: H = !1 } = e, { label: q = "Hierarchy Selector" } = e, { info: De = void 0 } = e, { show_label: bt = !0 } = e, { container: st = !0 } = e, { scale: je = null } = e, { min_width: Oe = void 0 } = e, { interactive: fe = !0 } = e, { gradio: V } = e, Pe, Ve, ve, He, Ee, Be = !1, Le = !1, ke = /* @__PURE__ */ new Set(), ee = "", ye = null, Ae = null, gt = {}, ot = {}, vt = {}, Re = /* @__PURE__ */ new Set(), kt = "";
  const vl = `hierarchy-selector-${Math.random().toString(36).slice(2)}`;
  function kl(s) {
    return Ge(s);
  }
  function yl(s, y, P) {
    const E = /* @__PURE__ */ Object.create(null), W = /* @__PURE__ */ Object.create(null);
    function te(le, re = "") {
      for (const N of le.items || [])
        E[Fe(N)] = Ge(N, re), N.help_id && (W[Fe(N)] = N.help_id);
      for (const N of le.folders || []) {
        const $ = rl(N, re);
        Ie(N) && (E[Ie(N)] = Ze($)), te(N, $);
      }
    }
    return te(s), { itemLabels: E, itemHelp: W };
  }
  function wl(s, y) {
    const P = vt[s];
    return !!P && P.every((E) => E.some((W) => y.has(W)));
  }
  function Fl(s) {
    const y = new Set(s);
    return s.filter((P) => !wl(P, y));
  }
  function Il(s) {
    const y = Tn(s);
    return y.length ? y.join(A) : String(s || "");
  }
  function Ze(s) {
    return o ? Il(s) : s;
  }
  function Ge(s, y = "") {
    return Ze(sl(s, y) || String(s.value || ""));
  }
  function Sl(s, y = "") {
    return o ? Ge(s, y) : x(s);
  }
  function Ml(s, y, P) {
    const E = [];
    function W(te, le = "", re = []) {
      for (const N of te.items || []) {
        const $ = sl(N, le), pe = $.lastIndexOf("/"), We = pe > -1 ? $.slice(0, pe) : le;
        E.push({
          ...N,
          search_key: `i:${Fe(N)}`,
          search_ancestors: re,
          search_name: x(N),
          search_path: We,
          search_text: Sl(N, le),
          search_display: Ge(N, le)
        });
      }
      for (const N of te.folders || []) {
        const $ = rl(N, le), pe = Ie(N);
        pe && E.push({
          ...N,
          search_folder: !0,
          search_key: `f:${$}`,
          search_ancestors: re,
          search_name: ze(N),
          search_path: le,
          search_text: o ? Ze($) : ze(N),
          search_display: Ze($)
        }), W(N, $, pe ? [...re, pe] : re);
      }
    }
    return W(s), E;
  }
  function Pl(s) {
    return gt[s] || zn(s);
  }
  function we(s, y = "change", P = void 0) {
    var E, W, te;
    t(46, M = ft(s)), (E = V == null ? void 0 : V.dispatch) == null || E.call(V, "input"), y === "select" && ((W = V == null ? void 0 : V.dispatch) == null || W.call(V, "select", P)), (te = V == null ? void 0 : V.dispatch) == null || te.call(V, "change"), Ue().then(me);
  }
  function yt(s, y = !1) {
    if (!fe) return;
    const P = Fe(s);
    n.includes(P) ? we(n.filter((E) => E !== P), "select", { value: P, selected: !1 }) : y || we([...n, P], "select", { value: P, selected: !0 });
  }
  function wt(s, y = !1) {
    if (!fe) return;
    const P = Ie(s);
    n.includes(P) ? we(n.filter((E) => E !== P), "select", { value: P, selected: !1 }) : y || we(Fl([...n, P]), "select", { value: P, selected: !0 });
  }
  function Ke(s, y) {
    s.search_folder ? wt(s, y) : yt(s, y);
  }
  function at(s) {
    if (!fe) return;
    const y = n.filter((P, E) => E !== s);
    we(y, "select", {
      value: n[s],
      selected: !1
    });
  }
  function Hl() {
    if (!fe || n.length === 0) return;
    const s = n;
    t(10, ee = ""), we([], "select", { value: s, selected: !1 });
  }
  function Bl(s) {
    ke.has(s) ? ke.delete(s) : ke.add(s), t(9, ke = new Set(ke)), Ue().then(me);
  }
  function me() {
    var We;
    if (!Ve || !Be) return;
    const s = Ve.getBoundingClientRect(), y = Math.max(Xe + Te, Ee ? Math.ceil(Ee.scrollHeight + Te) : Xe + Te), P = d ? y : C, E = s.top - qe - Ye, W = window.innerHeight - s.bottom - qe - Ye, te = W > E && (((We = i.folders[0]) == null ? void 0 : We.section) || E < P), le = Math.max(Xe + Te, te ? W : E), re = Math.min(P, le), N = te ? s.bottom + Ye : Math.max(qe, s.top - re - Ye), $ = Math.max(qe, s.left), pe = Math.max(240, Math.min(s.width, window.innerWidth - $ - qe));
    t(25, kt = `top:${Math.round(N)}px;left:${Math.round($)}px;width:${Math.round(pe)}px;height:${Math.round(re)}px;`);
  }
  function Qe() {
    var y;
    if (!fe) return;
    const s = Le;
    t(8, Be = !0), t(58, Le = !0), s || (y = V == null ? void 0 : V.dispatch) == null || y.call(V, "focus"), Ue().then(() => {
      ve == null || ve.focus(), me();
    });
  }
  function ct() {
    var s;
    !Be && !Le || (t(8, Be = !1), t(58, Le = !1), t(10, ee = ""), (s = V == null ? void 0 : V.dispatch) == null || s.call(V, "blur"));
  }
  function Ll() {
    Qe();
  }
  function Cl(s) {
    t(10, ee = s.currentTarget.value), Qe();
  }
  function Dl(s) {
    var y, P, E, W;
    !fe || s.target === ve || (P = (y = s.target).closest) != null && P.call(y, "button") || (W = (E = s.target).closest) != null && W.call(E, ".hierarchy-selector-chip") || (s.preventDefault(), Qe());
  }
  function Ft(s) {
    Pe != null && Pe.contains(s.target) || He != null && He.contains(s.target) || ct();
  }
  function It(s, y) {
    var P;
    fe && (t(22, ye = s), (P = y.dataTransfer) == null || P.setData("text/plain", String(s)), y.dataTransfer && (y.dataTransfer.effectAllowed = "move"));
  }
  function Vl() {
    t(22, ye = null), t(23, Ae = null);
  }
  function St(s, y) {
    if (y.preventDefault(), ye === null || ye === s) return;
    const P = [...n], [E] = P.splice(ye, 1);
    P.splice(s, 0, E), t(22, ye = null), t(23, Ae = null), we(P);
  }
  function El(s) {
    s.key === "Escape" ? (s.preventDefault(), ee ? t(10, ee = "") : ct()) : s.key === "Enter" && c && p.length ? (s.preventDefault(), Ke(p[0], gl(p[0], n))) : s.key === "ArrowDown" ? (s.preventDefault(), Qe()) : s.key === "Backspace" && !ee && n.length && at(n.length - 1);
  }
  function Al() {
    return ft(M);
  }
  Sn(() => {
    document.addEventListener("pointerdown", Ft, !0), window.addEventListener("resize", me), window.addEventListener("scroll", me, !0);
  }), In(() => {
    document.removeEventListener("pointerdown", Ft, !0), window.removeEventListener("resize", me), window.removeEventListener("scroll", me, !0);
  });
  const Nl = (s) => at(s), Tl = (s, y) => It(s, y), ql = (s, y) => {
    y.preventDefault(), t(23, Ae = s);
  }, zl = () => t(23, Ae = null), jl = (s, y) => St(s, y);
  function Ol(s) {
    Ne[s ? "unshift" : "push"](() => {
      ve = s, t(19, ve);
    });
  }
  function Rl() {
    ee = this.value, t(10, ee);
  }
  function Zl(s) {
    Ne[s ? "unshift" : "push"](() => {
      Ve = s, t(18, Ve);
    });
  }
  const Gl = (s, y) => Ke(s, y), Kl = (s, y, P) => {
    (P.key === "Enter" || P.key === " ") && (P.preventDefault(), Ke(s, y));
  };
  function Ql(s) {
    Ne[s ? "unshift" : "push"](() => {
      Ee = s, t(21, Ee);
    });
  }
  function Wl(s) {
    Ne[s ? "unshift" : "push"](() => {
      He = s, t(20, He);
    });
  }
  function Jl(s) {
    Ne[s ? "unshift" : "push"](() => {
      Pe = s, t(17, Pe);
    });
  }
  return l.$$set = (s) => {
    "elem_id" in s && t(0, L = s.elem_id), "elem_classes" in s && t(47, I = s.elem_classes), "visible" in s && t(1, F = s.visible), "value" in s && t(46, M = s.value), "hierarchy" in s && t(48, u = s.hierarchy), "height" in s && t(49, v = s.height), "display_mode" in s && t(50, j = s.display_mode), "breadcrumb_separator" in s && t(51, A = s.breadcrumb_separator), "sort_hierarchy" in s && t(52, S = s.sort_hierarchy), "search_empty_label" in s && t(2, _ = s.search_empty_label), "show_placeholder" in s && t(3, H = s.show_placeholder), "label" in s && t(4, q = s.label), "info" in s && t(5, De = s.info), "show_label" in s && t(6, bt = s.show_label), "container" in s && t(53, st = s.container), "scale" in s && t(54, je = s.scale), "min_width" in s && t(55, Oe = s.min_width), "interactive" in s && t(7, fe = s.interactive), "gradio" in s && t(56, V = s.gradio);
  }, l.$$.update = () => {
    l.$$.dirty[1] & /*value*/
    32768 && t(14, n = ft(M)), l.$$.dirty[1] & /*hierarchy, sort_hierarchy*/
    2228224 && t(13, i = An(u, S)), l.$$.dirty[1] & /*display_mode*/
    524288 && t(16, o = j === "breadcrumb"), l.$$.dirty[0] & /*normalizedHierarchy, breadcrumbMode*/
    73728 | l.$$.dirty[1] & /*breadcrumb_separator*/
    1048576 && t(24, { itemLabels: gt, itemHelp: ot } = yl(i), ot), l.$$.dirty[0] & /*normalizedHierarchy, breadcrumbMode*/
    73728 | l.$$.dirty[1] & /*breadcrumb_separator*/
    1048576 && t(64, f = Ml(i)), l.$$.dirty[0] & /*normalizedHierarchy*/
    8192 && t(11, { ancestorsByValue: vt, folderValues: Re } = Nn(i), Re), l.$$.dirty[0] & /*folderValues*/
    2048 && t(29, a = Re.size > 0), l.$$.dirty[0] & /*searchQuery*/
    1024 && t(63, r = ee.trim().toLowerCase()), l.$$.dirty[2] & /*searchTerm*/
    2 && t(15, c = r.length > 0), l.$$.dirty[0] & /*searchMode*/
    32768 | l.$$.dirty[2] & /*flatItems, searchTerm*/
    6 && t(12, p = c ? qn(f, r) : []), l.$$.dirty[0] & /*elem_id*/
    1 && t(28, g = L ? `${L}-panel` : `${vl}-panel`), l.$$.dirty[1] & /*height*/
    262144 && t(62, h = Number(v)), l.$$.dirty[2] & /*heightRows*/
    1 && t(60, d = h === 0), l.$$.dirty[1] & /*autoPanelHeight*/
    536870912 | l.$$.dirty[2] & /*heightRows*/
    1 && t(61, b = d ? 0 : Math.max(10, h || 10)), l.$$.dirty[1] & /*panelRows*/
    1073741824 && t(59, C = b * Xe + Te), l.$$.dirty[1] & /*container, focused, elem_classes*/
    138477568 && t(27, T = [
      "hierarchy-selector",
      st ? "hierarchy-selector-container" : "",
      Le ? "hierarchy-selector-focused" : "",
      ...Array.isArray(I) ? I : []
    ].filter(Boolean).join(" ")), l.$$.dirty[1] & /*scale, min_width*/
    25165824 && t(26, w = [
      je !== null ? `flex-grow:${je};` : "",
      Oe !== void 0 ? `min-width:${Oe}px;` : ""
    ].join("")), l.$$.dirty[0] & /*open, selectedValue, searchQuery, expanded, normalizedHierarchy, searchResults*/
    30464 | l.$$.dirty[1] & /*autoPanelHeight, panelHeight*/
    805306368 && Be && (n || ee || ke || i || p || d || C) && Ue().then(me);
  }, [
    L,
    F,
    _,
    H,
    q,
    De,
    bt,
    fe,
    Be,
    ke,
    ee,
    Re,
    p,
    i,
    n,
    c,
    o,
    Pe,
    Ve,
    ve,
    He,
    Ee,
    ye,
    Ae,
    ot,
    kt,
    w,
    T,
    g,
    a,
    kl,
    Pl,
    yt,
    wt,
    Ke,
    at,
    Hl,
    Bl,
    ct,
    Ll,
    Cl,
    Dl,
    It,
    Vl,
    St,
    El,
    M,
    I,
    u,
    v,
    j,
    A,
    S,
    st,
    je,
    Oe,
    V,
    Al,
    Le,
    C,
    d,
    b,
    h,
    r,
    f,
    Nl,
    Tl,
    ql,
    zl,
    jl,
    Ol,
    Rl,
    Zl,
    Gl,
    Kl,
    Ql,
    Wl,
    Jl
  ];
}
class Rn extends mn {
  constructor(e) {
    super(), vn(
      this,
      e,
      On,
      En,
      yn,
      {
        elem_id: 0,
        elem_classes: 47,
        visible: 1,
        value: 46,
        hierarchy: 48,
        height: 49,
        display_mode: 50,
        breadcrumb_separator: 51,
        sort_hierarchy: 52,
        search_empty_label: 2,
        show_placeholder: 3,
        label: 4,
        info: 5,
        show_label: 6,
        container: 53,
        scale: 54,
        min_width: 55,
        interactive: 7,
        gradio: 56,
        get_value: 57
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
    return this.$$.ctx[47];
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
    return this.$$.ctx[46];
  }
  set value(e) {
    this.$$set({ value: e }), Q();
  }
  get hierarchy() {
    return this.$$.ctx[48];
  }
  set hierarchy(e) {
    this.$$set({ hierarchy: e }), Q();
  }
  get height() {
    return this.$$.ctx[49];
  }
  set height(e) {
    this.$$set({ height: e }), Q();
  }
  get display_mode() {
    return this.$$.ctx[50];
  }
  set display_mode(e) {
    this.$$set({ display_mode: e }), Q();
  }
  get breadcrumb_separator() {
    return this.$$.ctx[51];
  }
  set breadcrumb_separator(e) {
    this.$$set({ breadcrumb_separator: e }), Q();
  }
  get sort_hierarchy() {
    return this.$$.ctx[52];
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
    return this.$$.ctx[53];
  }
  set container(e) {
    this.$$set({ container: e }), Q();
  }
  get scale() {
    return this.$$.ctx[54];
  }
  set scale(e) {
    this.$$set({ scale: e }), Q();
  }
  get min_width() {
    return this.$$.ctx[55];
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
    return this.$$.ctx[56];
  }
  set gradio(e) {
    this.$$set({ gradio: e }), Q();
  }
  get get_value() {
    return this.$$.ctx[57];
  }
}
export {
  Rn as default
};
