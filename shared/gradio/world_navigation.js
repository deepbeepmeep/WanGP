// Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Any Y-up viewer can provide a camera position and a displacement in world units.
// The capture area and the occupied cells are independent of the current view.
window.WangpWorldNavigation = class WorldNavigation {
  constructor(THREE, rules) {
    const point = coords => new THREE.Vector3().fromArray(coords);
    this.origin = point(rules.origin);
    this.radius = rules.radius;
    this.ground = rules.ground;
    this.paths = (rules.paths || []).map(([a, b]) => new THREE.Line3(point(a), point(b)));
    this.width = rules.path_radius;
    this.nearest = new THREE.Vector3();
    this.cell = rules.body;
    this.head = rules.head;
    this.drop = rules.drop;
    this.layers = new Map();
    this.bounds = !!this.radius;
    this.obstacles = !!this.cell;
  }

  // The same sparse grid as scripted moves, per layer. Backgrounds have none.
  static async grid(url, signal) {
    if (!url) return null;
    const response = await fetch(url, {signal});
    if (!response.ok) throw Error('Could not load obstacle data');
    return new Set(new Float64Array(await response.arrayBuffer()));
  }

  contains(p) {
    if (p.distanceToSquared(this.origin) <= this.radius ** 2) return true;
    if (this.ground && Math.abs(p.y - this.origin.y) <= this.ground.height * .5) {
      const {rows, cell} = this.ground, half = rows.length >> 1;
      const x = Math.round((p.x - this.origin.x) / cell) + half;
      const z = Math.round((p.z - this.origin.z) / cell) + half;
      if (rows[z]?.[x] === '1') return true;
    }
    for (const path of this.paths) {
      const closest = path.start.equals(path.end) ? path.start : path.closestPointToPoint(p, true, this.nearest);
      if (p.distanceToSquared(closest) <= this.width ** 2) return true;
    }
    return false;
  }

  touches(p) {
    // Test a sphere at eye level and a narrower body down to the knees.
    // Measure to the box of each occupied cell so a flat wall stays flat
    // when the camera slides across cell boundaries.
    const cell = this.cell, head = this.head / cell, drop = this.drop / cell;
    const x = (p.x - this.origin.x) / cell, y = (p.y - this.origin.y) / cell, z = (p.z - this.origin.z) / cell;
    const r = Math.max(head, 1) + .5;
    if (Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) > 32768 + r + drop) return false;
    for (let i = Math.ceil(x - r); i <= x + r; ++i) {
      for (let k = Math.ceil(z - r); k <= z + r; ++k) {
        const radial = Math.max(0, Math.abs(x - i) - .5) ** 2 + Math.max(0, Math.abs(z - k) - .5) ** 2;
        if (radial > Math.max(1, head * head)) continue;
        const limit = Math.sqrt(Math.max(0, head * head - radial)) + .5;
        const below = radial <= 1 ? Math.max(limit, drop + .5) : limit;
        for (let j = Math.ceil(y - below); j <= y + limit; ++j) {
          const key = (i * 65536 + j) * 65536 + k;
          for (const grid of this.layers.values()) if (grid.has(key)) return true;
        }
      }
    }
    return false;
  }

  blocked(p) {
    if (this.bounds && !this.contains(p)) return 'Edge of generated area';
    if (this.obstacles && this.touches(p)) return 'Obstacle';
    return '';
  }

  move(position, delta) {
    const length = delta.length();
    if (!length || !Number.isFinite(length)) return '';
    if (!this.bounds && !this.obstacles) {position.add(delta); return '';}
    // Sweep even a boosted stride or one large pinch. Cap work per event by
    // shortening very long jumps, never by increasing the sampling interval.
    const step = Math.min(this.bounds ? Math.min(this.radius, this.width || Infinity) / 4 : Infinity,
                          this.bounds && this.ground ? this.ground.cell / 2 : Infinity,
                          this.obstacles ? this.cell / 2 : Infinity);
    const count = Math.ceil(length / step);
    const stride = delta.clone().divideScalar(count), target = position.clone();
    let reason = '';
    for (let i = 0; i < Math.min(count, 256); i++) {
      target.copy(position).add(stride);
      const hit = this.blocked(target);
      if (!hit) {position.copy(target); continue;}
      reason = hit;
      // Keep motion parallel to a wall. Bisect each blocked component so
      // speed and frame rate do not change the stopping distance.
      let advanced = false;
      for (const axis of ['x', 'z', 'y']) {
        if (!stride[axis]) continue;
        target.copy(position);
        const start = position[axis];
        target[axis] += stride[axis];
        if (!this.blocked(target)) {position.copy(target); advanced = true; continue;}
        let low = 0, high = 1;
        for (let n = 0; n < 9; n++) {
          const mid = (low + high) / 2;
          target[axis] = start + stride[axis] * mid;
          if (this.blocked(target)) high = mid;
          else low = mid;
        }
        position[axis] = start + stride[axis] * low;
      }
      if (!advanced) break;
    }
    return reason;
  }
};

// Fixed overhead view, with -Z (the initial forward direction) at the top.
// Only the marker moves during a level walk. No second render loop or WebGL context.
window.WangpWorldNavigation.Minimap = class WalkMinimap {
  constructor(host, nav, distance) {
    this.nav = nav;
    this.root = host.appendChild(document.createElement('div'));
    this.root.className = 'walk-minimap';
    this.root.setAttribute('role', 'img');
    this.root.setAttribute('aria-label', 'Minimap showing your position and direction, starting point, generated area and obstacles');
    this.canvas = this.root.appendChild(document.createElement('canvas'));
    this.canvas.width = this.canvas.height = 192;
    this.marker = this.root.appendChild(document.createElement('div'));
    this.marker.className = 'walk-heading';
    this.marker.innerHTML = `<svg viewBox="0 0 64 64" aria-hidden="true">
      <path d="M32 32 12 9Q32 -4 52 9Z" fill="#ffffff70"/>
      <path d="M32 19 41 42 32 38 23 42Z" stroke="#092236" stroke-linejoin="round" stroke-width="2.5" fill="#fff"/>
    </svg>`;
    const legend = this.root.appendChild(document.createElement('div'));
    legend.className = 'walk-legend';
    legend.innerHTML = (nav.radius ? '<span class="walk-area">Walkable</span>' : '') +
                       (nav.cell ? '<span class="walk-solid">Obstacles</span>' : '') +
                       '<span class="walk-start">Start</span>';

    // Fit the extent of the entire walk, including asymmetric recovered paths.
    const {origin, ground} = nav, r = nav.radius || distance;
    let left = origin.x - r, right = origin.x + r, top = origin.z - r, bottom = origin.z + r;
    const include = (x, z, pad) => {
      left = Math.min(left, x - pad); right = Math.max(right, x + pad);
      top = Math.min(top, z - pad); bottom = Math.max(bottom, z + pad);
    };
    if (ground) {
      const {rows, cell} = ground, half = rows.length >> 1;
      rows.forEach((row, z) => {
        for (let x = 0; x < row.length; x++) if (row[x] === '1')
          include(origin.x + (x - half) * cell, origin.z + (z - half) * cell, cell / 2);
      });
    }
    for (const {start, end} of nav.paths) {
      include(start.x, start.z, nav.width);
      include(end.x, end.z, nav.width);
    }
    this.x = (left + right) / 2;
    this.z = (top + bottom) / 2;
    this.extent = Math.max(right - left, bottom - top);
  }

  sameGrids() {
    // A hidden map must not keep retired scene regions or their grids alive.
    if (this.gridCount !== this.nav.layers.size) return false;
    for (const grid of this.nav.layers.values()) if (!this.grids.has(grid)) return false;
    return true;
  }

  update(position, yaw) {
    const {nav, marker} = this;
    const x = position.x - this.x, z = position.z - this.z;
    // Keep both the start and the player in view even with the bounds disabled.
    const range = Math.max(1, 2 * Math.max(Math.abs(x), Math.abs(z)) / this.extent);
    const span = 1.22 * this.extent * 2 ** Math.ceil(Math.log2(range));
    if (span !== this.span || this.y !== position.y || this.avoid !== nav.obstacles || !this.sameGrids()) {
      this.span = span;
      this.y = position.y;
      this.avoid = nav.obstacles;
      this.gridCount = nav.layers.size;
      this.grids = new WeakSet(nav.layers.values());
      this.draw();
    }
    marker.style.left = (50 + 100 * x / span) + '%';
    marker.style.top = (50 + 100 * z / span) + '%';
    marker.style.transform = `translate(-50%,-50%) rotate(${-yaw}rad)`;
  }

  draw() {
    const {nav, canvas, span, y} = this, {origin, cell} = nav;
    const ctx = canvas.getContext('2d'), n = canvas.width, scale = n / span;
    const left = this.x - span / 2, top = this.z - span / 2;
    const ox = (origin.x - left) * scale, oz = (origin.z - top) * scale;
    ctx.fillStyle = '#14232a';
    ctx.fillRect(0, 0, n, n);
    if (nav.radius) {
      // Sample the actual boundary test at eye height, including sloping paths.
      const p = origin.clone();
      p.y = y;
      ctx.fillStyle = '#62d8a4';
      for (let j = 0; j < n; j++) {
        p.z = top + (j + .5) / scale;
        let start = -1;
        for (let i = 0; i <= n; i++) {
          p.x = left + (i + .5) / scale;
          if (i < n && nav.contains(p)) {
            if (start < 0) start = i;
          } else if (start >= 0) {
            ctx.fillRect(start, j, i - start, 1);
            start = -1;
          }
        }
      }
    }
    if (cell) {
      // Project each occupied column once. The rounded margin is the horizontal
      // clearance of the head sphere or the narrower body at this elevation.
      const solids = new Map(), eye = (y - origin.y) / cell;
      for (const grid of nav.layers.values()) for (const key of grid) {
        const xy = Math.round(key / 65536), x = Math.round(xy / 65536), z = key - xy * 65536;
        const dy = eye - (xy - x * 65536);
        const head = (nav.head / cell) ** 2 - Math.max(0, Math.abs(dy) - .5) ** 2;
        const margin = Math.max(head, dy >= -.5 && dy <= nav.drop / cell + .5 ? 1 : -1);
        if (margin < 0) continue;
        const column = x * 65536 + z;
        if (margin > (solids.get(column) ?? -1)) solids.set(column, margin);
      }
      const walls = new Path2D(), clearance = new Path2D(), unit = cell * scale;
      for (const [key, margin] of solids) {
        const i = Math.round(key / 65536), k = key - i * 65536;
        const x = ox + (i - .5) * unit, z = oz + (k - .5) * unit, r = Math.sqrt(margin) * unit;
        if (x + unit + r < 0 || z + unit + r < 0 || x - r > n || z - r > n) continue;
        if (this.avoid) clearance.roundRect(x - r, z - r, unit + 2*r, unit + 2*r, r);
        walls.rect(x, z, unit, unit);
      }
      ctx.fillStyle = '#435461';
      ctx.fill(clearance);
      ctx.fillStyle = '#a8b7c3';
      ctx.fill(walls);
    }
    ctx.fillStyle = '#08181f24';
    for (let i = n / 8; i < n; i += n / 8) {
      ctx.fillRect(i, 0, 1, n);
      ctx.fillRect(0, i, n, 1);
    }
    ctx.beginPath();
    ctx.arc(ox, oz, 3.5, 0, 2 * Math.PI);
    ctx.fillStyle = '#14232a';
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.75;
    ctx.stroke();
  }
};
