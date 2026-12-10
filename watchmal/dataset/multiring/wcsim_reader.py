"""
WCSim ROOT files to the inputs of MultiRingSegmenter, made as the training data (wcsim_root_to_h5.py, then HyperKSparseCNN3D):
digits of the 20-inch PMTs of all the triggers of the event, the earliest digit of each PMT, in PMT order, with the PMT
position (cm), the raw digit time (ns) and the charge (p.e.).
first_trigger: digits of the first trigger only, the input Coral gives the network.
add_true_hit: true_frac, the share of each true ring in the true photons of each hit (column 0: no true ring, i.e. dark
noise or a particle beyond max_rings), the true rings being the primary particles ranked by their photons in the kept digits,
and true_track_id, their track ids (-1 for an empty slot). ring_dice compares them with the rings of segment().
add_true_parent: vertex and, for each true ring, the pdg code, energy (MeV) and direction of its particle.
Needs ROOT with libWCSimRoot.

    for ev in read_wcsim("wcsim_output.root", add_true_hit=True):
        rings = segmenter.segment(ev["xyz"], ev["q"], ev["t"], ev["tube_id"])
        print(ring_dice(rings, ev))
"""
import numpy as np
import ROOT
from scipy.optimize import linear_sum_assignment

ROOT.gSystem.Load("libWCSimRoot")


def _primaries(trigger):
    """track id -> primary track id: the ancestor without parent, or the child of a thrown pi0; -1 if the chain breaks."""
    tracks = trigger.GetTracks()
    info = {}
    for i in range(trigger.GetNtrack()):
        k = tracks.At(i)
        info[k.GetId()] = (k.GetParentId(), k.GetIpnu(), k.GetE())

    def up(t):
        seen = set()
        while t in info and t not in seen:
            seen.add(t)
            p, pdg, e = info[t]
            if p == 0 and pdg != 0 and e > 0:
                return t
            if p in info and info[p][1] == 111 and info[p][0] == 0:
                return t
            t = p
        return -1

    return {t: up(t) for t in info}


def _truth(photon_primary, photon_ids, max_rings):
    """(true_frac, true_track_id) of the kept digits from the primary of every true photon and the photon ids of each digit."""
    used = np.zeros(len(photon_primary), np.float32)
    flat = np.concatenate(photon_ids) if photon_ids else np.zeros(0, np.int64)
    used[flat] = 1
    if not flat.size:
        used[:] = 1
    u, inv = np.unique(photon_primary, return_inverse=True)
    sums = np.bincount(inv, weights=used, minlength=len(u))
    top = u[u != -1][np.argsort(-sums[u != -1])][:max_rings]
    slot = np.zeros(len(u), np.int64)
    slot[np.searchsorted(u, top)] = np.arange(1, len(top) + 1)
    photon_slot = slot[inv]
    frac = np.zeros((len(photon_ids), max_rings + 1), np.float32)
    for i, ids in enumerate(photon_ids):
        if len(ids):
            frac[i] = np.bincount(photon_slot[ids], minlength=max_rings + 1) / len(ids)
        else:
            frac[i, 0] = 1
    return frac, np.r_[top, -np.ones(max_rings - len(top), np.int64)]


def read_wcsim(path, add_true_hit=False, add_true_parent=False, max_rings=5, first_trigger=False):
    """Yields one dict per event: xyz, q, t, tube_id (the arguments of segment and count_rings), and the truth asked for."""
    f = ROOT.TFile.Open(path)
    geo = f.Get("wcsimGeoT")
    geo.GetEntry(0)
    g = geo.wcsimrootgeom
    pos = {}
    for i in range(g.GetWCNumPMT()):
        p = g.GetPMT(i)
        pos[p.GetTubeNo()] = (p.GetPosition(0), p.GetPosition(1), p.GetPosition(2))
    tree = f.Get("wcsimT")
    truth = add_true_hit or add_true_parent
    for entry in range(tree.GetEntries()):
        tree.GetEntry(entry)
        event = tree.wcsimrootevent
        digits, photon_ids, photon_primary, tracks = [], [], [], {}
        for k in range(1 if first_trigger else event.GetNumberOfEvents()):
            trigger = event.GetTrigger(k)
            d = trigger.GetCherenkovDigiHits()
            for i in range(trigger.GetNcherenkovdigihits()):
                digits.append((d.At(i).GetTubeId(), d.At(i).GetT(), d.At(i).GetQ()))
                photon_ids.append(np.array(list(d.At(i).GetPhotonIds()), np.int64))
            if truth:
                prim = _primaries(trigger)
                hits, times = trigger.GetCherenkovHits(), trigger.GetCherenkovHitTimes()
                for i in range(trigger.GetNcherenkovhits()):
                    h = hits.At(i)
                    photon_primary += [prim.get(times.At(h.GetTotalPe(0) + j).GetParentID(), -1) for j in range(h.GetTotalPe(1))]
                for i in range(trigger.GetNtrack()):
                    trk = trigger.GetTracks().At(i)
                    tracks[trk.GetId()] = trk
        tube = np.array([x[0] for x in digits], np.int64)
        t = np.array([x[1] for x in digits], np.float32)
        q = np.array([x[2] for x in digits], np.float32)
        order = np.lexsort((t, tube))
        keep = order[np.unique(tube[order], return_index=True)[1]]
        ev = {"xyz": np.array([pos[x] for x in tube[keep]], np.float32).reshape(-1, 3), "q": q[keep], "t": t[keep], "tube_id": tube[keep]}
        if truth:
            frac, top = _truth(np.array(photon_primary, np.int64), [photon_ids[i] for i in keep], max_rings)
            if add_true_hit:
                ev.update(true_frac=frac, true_track_id=top)
            if add_true_parent:
                ev["vertex"] = np.array([event.GetTrigger(0).GetVtx(i) for i in range(3)], np.float32)
                ev["parent_pdg"] = np.array([tracks[x].GetIpnu() for x in top if x >= 0], np.int64)
                ev["parent_energy_mev"] = np.array([tracks[x].GetE() for x in top if x >= 0], np.float32)
                d = np.array([[tracks[x].GetDir(i) for i in range(3)] for x in top if x >= 0], np.float32).reshape(-1, 3)
                ev["parent_dir"] = d / np.linalg.norm(d, axis=1, keepdims=True)
        yield ev


def ring_dice(rings, ev):
    """Charge dice of each true ring with its predicted ring, matched one to one by the Hungarian method:
    2 sum_i min(P_ik, q_i y_ig) / (sum_i P_ik + sum_i q_i y_ig), P the charge of predicted ring k on hit i, q y the true charge of ring g.
    Returns dice per true ring with photons (0 if unmatched), the matched ring index (-1) and the numbers of true and predicted rings."""
    row = {x: i for i, x in enumerate(ev["tube_id"].tolist())}
    P = np.zeros((len(row), len(rings)))
    for k, r in enumerate(rings):
        np.add.at(P[:, k], [row[x] for x in np.asarray(r.tube_id).tolist()], np.asarray(r.charge_pe, np.float64))
    Y = ev["true_frac"][:, 1:] * ev["q"][:, None].astype(np.float64)
    Y = Y[:, Y.sum(0) > 0]
    D = 2 * np.minimum(P[:, :, None], Y[:, None, :]).sum(0) / (P.sum(0)[:, None] + Y.sum(0)[None, :])
    dice, match = np.zeros(Y.shape[1]), -np.ones(Y.shape[1], np.int64)
    if len(rings) and Y.shape[1]:
        r, c = linear_sum_assignment(-D)
        dice[c], match[c] = D[r, c], r
    return {"dice": dice, "match": match, "n_true": Y.shape[1], "n_pred": len(rings)}
