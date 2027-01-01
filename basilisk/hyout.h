/**
Written for the hybrid method; not part of https://github.com/comphy-lab/Bursting-Bubble.
*/

/** # hyout.h -- output event; included at the END of approach.c so that it runs after adapt, probe and log. */
extern int link (const char * from, const char * to);   // unistd.h itself upsets qcc



/** Rank 0 writes image[0..len) to <name>~, reads it back byte for byte, and only then renames it to <name>. A failed or damaged copy is
written again; after three tries the job goes down, with any older file under <name> untouched. */
int hyDumpBad = 0;   // copies that failed and were written again
#ifndef HYSPOIL      // for the test program only: damages a staged copy
#define HYSPOIL(tmp,try)
#endif
int fsync (int);
static int hy_write_once (const char * tmp, const char * image, size_t len) {
  remove (tmp);
  FILE * fh = fopen (tmp, "w"); if (!fh) return 0;
  int ok = fwrite (image, 1, len, fh) == len;
  if (fflush (fh)) ok = 0;
  if (ok && fsync (fileno (fh))) ok = 0;
  if (fclose (fh)) ok = 0;
  return ok;
}
static int hy_same (const char * tmp, const char * image, size_t len) {
  FILE * fh = fopen (tmp, "r"); if (!fh) return 0;
  size_t nb = 1 << 22, at = 0, n; char * b = malloc (nb); if (!b) hy_die ("no memory for reading a dump back");
  int ok = 1;
  while (ok && (n = fread (b, 1, nb, fh)) > 0) { if (at + n > len || memcmp (b, image + at, n)) ok = 0; at += n; }
  if (ferror (fh) || at != len) ok = 0;
  fclose (fh); free (b);
  return ok;
}
static void hy_store (const char * name, const char * image, size_t len) {
  char tmp[strlen(name) + 2]; strcpy (tmp, name); strcat (tmp, "~");
  for (int k = 0; k < 3; k++) {
    int ok = hy_write_once (tmp, image, len);
    HYSPOIL (tmp, k);
    if (ok && hy_same (tmp, image, len) && !rename (tmp, name)) return;
    hyDumpBad++; fprintf (ferr, "hybrid: %s failed its check, try %d, i %d\n", name, k + 1, iter);
  }
  hy_die ("a dump is still bad on disk after three tries");
}

/** Same file as dump(), byte for byte, but written by rank 0 alone. In dump() every rank seeks and writes in one growing file; on
a parallel file system (Lustre) a rank's block was often written several kB off its place, without an error (seen with 32 ranks). */
void hy_dump_checked (const char * name) {
#if _MPI
  scalar * dlist = dump_list (all, true);
  scalar size[];
  scalar * slist = list_concat ({size}, dlist); free (dlist);
  struct DumpHeader header = { t, list_len(slist), iter, depth(), npe(), dump_version };
  foreach_dimension()
    header.n.x = Dimensions.x;
  scalar index = {-1};
  index = new scalar;
  z_indexing (index, false);
  subtree_size (size, false);
  long rec = sizeof(unsigned) + header.len*sizeof(double), ni = sizeof(double) + rec;
  Array * a = array_new();
  foreach_cell() {
    if (is_local (cell)) {
      double where = index[]; unsigned flags = is_leaf (cell) ? leaf : 0;
      array_append (a, &where, sizeof(double)); array_append (a, &flags, sizeof(unsigned));
      for (scalar s in slist) {
	double val = s[];
	array_append (a, &val, sizeof(double));
      }
    }
    if (is_leaf (cell))
      continue;
  }
  delete ({index});
  long mine = a->len, all_bytes = 0;
  MPI_Allreduce (&mine, &all_bytes, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (all_bytes > 2000000000L) hy_die ("dump too large for one gather");
  int n = mine, * c = NULL, * o = NULL; char * b = NULL;
  if (pid() == 0) {
    c = malloc (npe()*sizeof(int)); o = malloc (npe()*sizeof(int)); b = malloc (all_bytes);
    if (!c || !o || !b) hy_die ("no memory for gathering a dump");
  }
  MPI_Gather (&n, 1, MPI_INT, c, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (pid() == 0) { long tot = 0; for (int k = 0; k < npe(); k++) { o[k] = tot; tot += c[k]; } }
  MPI_Gatherv (a->p, n, MPI_BYTE, b, c, o, MPI_BYTE, 0, MPI_COMM_WORLD);
  array_free (a);
  if (pid() == 0) {
    // the header goes to memory first, so that dump_header() cannot meet a disk error and leave on its own
    char * h = NULL; size_t hl = 0; FILE * mh = open_memstream (&h, &hl); if (!mh) hy_die ("no memory for a dump header");
    dump_header (mh, &header, slist);
    if (fclose (mh)) hy_die ("no memory for a dump header");
    long cells = all_bytes/ni; size_t len = hl + cells*rec;
    char * image = malloc (len), * seen = calloc (cells, 1); if (!image || !seen) hy_die ("no memory for a dump");
    memcpy (image, h, hl); free (h);
    for (long k = 0; k < cells; k++) {
      double where; memcpy (&where, b + k*ni, sizeof(double)); long j = (long) where;
      if (j < 0 || j >= cells || seen[j]) hy_die ("cell numbering of a dump is not one to one");
      seen[j] = 1; memcpy (image + hl + j*rec, b + k*ni + sizeof(double), rec);
    }
    free (seen); free (b); free (c); free (o);
    hy_store (name, image, len);
    free (image);
  }
  free (slist);
#else
  dump (file = name);
#endif
}

void hy_dump (const char * tag) {
  char name[120];
  sprintf (name, "dumps/%s-t%.8f", tag, t);
  hy_dump_checked (name);
}

/** poisson.h raises the sweeps per cycle of the viscous solve (up to 100) whenever a cycle gains less than 1.2, and centered.h hands that number to
the next step, so one slow spot can make every later step up to 25 times dearer without fewer cycles (seen: from 2 to 30 s per step; a
restart sets it back to 4). Only the starting guess of the next step is capped here: tolerance, equations and the rise within a step are as before. */
#ifndef HYRELAX
#define HYRELAX 8
#endif

event hyOutput (i++) {
  hy_agree();
  if (mgu.nrelax > HYRELAX) mgu.nrelax = HYRELAX;
  static double wall0 = -1.; static timer tw; static int i0 = -1;
  if (wall0 < 0.) { tw = timer_start(); wall0 = 0.; i0 = i; }
  long cells = 0; int lmax = 0, lrim = 100;
  double xq = hyClosed ? g_zbase : g_zn, dq = hyClosed ? max(2.5*g_rbase, hyRmin) : hyDnear;
  foreach (reduction(min:lrim))
    if (f[] > 1e-6 && f[] < 1. - 1e-6 && sq(x - xq) + sq(y) < sq(dq) && (!hyClosed || x > g_zbase - 0.0024) && level < lrim) lrim = level;
  foreach (reduction(+:cells) reduction(max:lmax)) { cells++; if (level > lmax) lmax = level; }
  double w = timer_elapsed (tw);
  if (pid() == 0) {
    static FILE * fp = NULL;
    if (!fp) { fp = fopen ("hylog", "a"); if (!fp) hy_die ("cannot open hylog");
      fprintf (fp, "# i t dt closed lneck edge r_n z_n r_base z_base q_jet cells lmax lrim mgp mgpf mgu wall\n"); }
    fprintf (fp, "%d %.12f %.6e %d %d %d %.8e %.8e %.8e %.8e %.8e %ld %d %d %d %d %d %.2f\n",
	     i, t, dt, hyClosed, g_lneck, hyEdge, g_rn, g_zn, g_rbase, g_zbase, g_qjet, cells, lmax, lrim, mgp.i, mgpf.i, mgu.i, w);
    if (fflush (fp) || ferror (fp)) hy_die ("hylog not written");
  }
  bool stop = (hyClosed && g_rbase >= hyRjStop) || (hyStepsMax > 0 && i - i0 >= hyStepsMax) || (i > i0 && dt < 1e-12);
  if ((i - i0) % hyEvery == 0 || stop) hy_surface();
  if (!hyClosed && g_rn > 0.) {
    bool hit = false; double thr = 0.;
    while (hyRn[hyIn] > 0. && g_rn <= hyRn[hyIn]) { hit = true; thr = hyRn[hyIn++]; }
    if (hit && i > i0) { char s[40]; sprintf (s, "rn%.5f", thr); hy_dump (s); }
  }
  if (hyNew) { hyNew = 0; hy_surface(); hy_dump ("closed"); }   // first connected cap: the step on which closure is latched
  bool dense = hyClosed ? (g_rbase < 0.003 && hyIj < 1) : (g_rn > 0. && g_rn < 0.0025);
  if (dense) {
    if (hyNextDense < 0.) hyNextDense = t;
    if (t >= hyNextDense) { hy_dump ("dense"); hyNextDense = t + hyDense; }
  }
  if (hyClosed && g_rbase > 0.) {
    bool hit = false; double thr = 0.;
    while (g_rbase >= hyRj[hyIj]) { hit = true; thr = hyRj[hyIj++]; }
    if (hit) { char s[40]; sprintf (s, "rj%.4f", thr); hy_dump (s); if (hyIj == 4) hyNextLate = t + hyLate; }
    else if (hyIj == 4 && t >= hyNextLate) { hy_dump ("late"); hyNextLate = t + hyLate; }
  }
  // clean stop on request (file STOP: by hand or by the job script)
  int ask = 0;
  if ((i - i0) % 20 == 0) {
    if (pid() == 0) { FILE * fp = fopen ("STOP", "r"); if (fp) { ask = 1; fclose (fp); } }
#if _MPI
    MPI_Bcast (&ask, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
  }
  // checkpoint every 400 steps or hyCkpt seconds, whichever comes first; the clock of rank 0 decides for all
  static double last = 0.; double due = w - last >= hyCkpt;
#if _MPI
  MPI_Bcast (&due, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
  if (((i - i0) % 400 == 0 && i > i0) || due || stop || ask) {
    last = w;
    hy_dump_checked ("restart.tmp");
    hy_state (true);
#if _MPI
    MPI_Barrier (MPI_COMM_WORLD);
#endif
    if (pid() == 0) {   // all latches sit in hystate, with the iteration checked at restore
      // two rolling checkpoints: the last one stays as restart.1 / hystate.1 (hard links, so restart itself never goes missing)
      remove ("restart.1"); remove ("hystate.1");
      FILE * fh = fopen ("hystate", "r");   // absent on the first checkpoint
      if (fh) {
	fclose (fh);
	if (link ("restart", "restart.1") || link ("hystate", "hystate.1")) fprintf (ferr, "hybrid: older checkpoint not kept\n");
      }
      if (rename ("restart.tmp", "restart") || rename ("hystate.tmp", "hystate")) hy_die ("cannot publish the checkpoint");
    }
  }
  if (i > i0 && dt < 1e-12) hyFail = 1;
  if (stop || ask) {
    if (pid() == 0) {
      fprintf (ferr, "hybrid: stop at i %d t %.10f\n", i, t);
      FILE * fp = fopen (hyFail ? "FAILED" : stop ? "DONE" : "PAUSED", "w"); if (fp) fclose (fp);   // read by the next job of the chain
    }
    return 1;
  }
}
