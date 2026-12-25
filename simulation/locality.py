"""Per-machine speed for each request class, when locality is enabled."""


class LocalityModel:
    def __init__(
        self,
        request_types,
        gain=0.30,
        cross_decay=0.10,
        decay_per_second=1.0 / 900.0,
        cap=1.0,
        max_speedup=2.0
    ):
        self.request_types = list(request_types)
        self.gain = float(gain)
        self.cross_decay = float(cross_decay)
        self.decay_per_second = float(decay_per_second)
        self.cap = float(cap)
        self.max_speedup = float(max_speedup)

        self.affinities = {}
        self.updated_at = {}

    def _decay(self, vm_id, now):
        if now is None:
            return

        values = self.affinities.setdefault(
            vm_id, {name: 0.0 for name in self.request_types}
        )
        last = self.updated_at.get(vm_id)

        if last is not None and now > last:
            factor = pow(
                2.718281828459045, -self.decay_per_second * (now - last)
            )

            for name in self.request_types:
                values[name] *= factor

        self.updated_at[vm_id] = now

    def affinity(self, vm_id, request_type, now=None):
        self._decay(vm_id, now)

        values = self.affinities.setdefault(
            vm_id, {name: 0.0 for name in self.request_types}
        )

        return values.get(request_type, 0.0)

    def speed(self, vm_id, request_type, now=None):
        value = self.affinity(vm_id, request_type, now)

        return 1.0 + (self.max_speedup - 1.0) * value

    def on_served(self, vm_id, request_type, now=None):
        self._decay(vm_id, now)

        values = self.affinities.setdefault(
            vm_id, {name: 0.0 for name in self.request_types}
        )

        for name in self.request_types:
            if name == request_type:
                continue

            values[name] *= (1.0 - self.cross_decay)

        values[request_type] = min(
            self.cap, values.get(request_type, 0.0) + self.gain
        )

    def snapshot(self, vm_id, now=None):
        self._decay(vm_id, now)

        return dict(self.affinities.setdefault(
            vm_id, {name: 0.0 for name in self.request_types}
        ))
