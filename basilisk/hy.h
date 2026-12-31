/**
Written for the hybrid method; not part of https://github.com/comphy-lab/Bursting-Bubble.
*/

/** # hy.h -- neck-centred refinement, radius-triggered dumps and dense surface
output for the approach restart. Included by approach.c.

hyMode = 0 : mesh rule of the driver the restart comes from, only the extra output is active (control).
hyMode = 1 : before closure  h <= max(r_n, d)/hyN, d = distance to (z_n, 0),
             between levels hyFar and hyCap;
             after closure   h <= h_cap + max(0, d - R)/hyN, R = max(2.5 r_j, hyRmin),
             d = distance to (z_base, 0); below the base (32 cap cells) hyCap - 1.
Doubling hyN and adding one to hyCap makes the neck mesh one level finer at
every radius, so neighbouring runs never share the neck mesh. */
int hyPass = 6, hyMode = 0, hyCap = 16, hyFar = 14, hyEvery = 5, hyClosed = 0, hyStepsMax = 0;
double hyRim = 0.0131, hyDnear = 0.08, hyBuf = 0.0049, hyRn0 = 0.02328, hyZn0 = -1.6049;
#include <errno.h>
int hyEdge = 0, g_lneck = -1, hyLost = 0, hyHave = 0, hyFail = 0, hyNew = 0;
double hyN = 20., hyRmin = 0.01, hyRjStop = 0.04, hyDense = 2e-6, hyLate = 1e-4, hyCkpt = 3600.;
double g_rn = -1., g_zn = -1000., g_zfl = -1000.;
double hyNextDense = -1., hyNextLate = -1.;
int hyIn = 0, hyIj = 0;
static double hyRn[] = {0.02,0.0144,0.012,0.010,0.0085,0.007,0.006,0.0051,0.0042,0.0034,0.003,0.00227,0.00151,0.00101,0.00067,0.00045,0.0003,0.};
static double hyRj[] = {0.003,0.004,0.0055,0.008,1e9};

/** One rank cannot go on: take the whole job down, never leave the others waiting. */
void hy_die (const char * why) {
  fprintf (ferr, "hybrid: FATAL %s, i %d t %.10f\n", why, iter, t); fflush (ferr);
#if _MPI
  MPI_Abort (MPI_COMM_WORLD, 1);
#endif
  exit (1);
}

void hy_params (void) {
  FILE * fp = fopen ("hybrid.params", "r");
  if (!fp) { fprintf (ferr, "ERROR: hybrid.params missing\n"); exit (1); }
  char k[64]; double v;
  int got;
  while ((got = fscanf (fp, " %63[^= \n]=%lf", k, &v)) == 2) {
    if      (!strcmp (k, "hyMode"))     hyMode = v;
    else if (!strcmp (k, "hyCap"))      hyCap = v;
    else if (!strcmp (k, "hyFar"))      hyFar = v;
    else if (!strcmp (k, "hyEvery"))    hyEvery = v;
    else if (!strcmp (k, "hyStepsMax")) hyStepsMax = v;
    else if (!strcmp (k, "hyPass"))     hyPass = v;
    else if (!strcmp (k, "hyRim"))      hyRim = v;
    else if (!strcmp (k, "hyCkpt"))     hyCkpt = v;
    else if (!strcmp (k, "hyRn0"))      hyRn0 = v;
    else if (!strcmp (k, "hyZn0"))      hyZn0 = v;
    else if (!strcmp (k, "hyN"))        hyN = v;
    else if (!strcmp (k, "hyRmin"))     hyRmin = v;
    else if (!strcmp (k, "hyRjStop"))   hyRjStop = v;
    else if (!strcmp (k, "hyDense"))    hyDense = v;
    else if (!strcmp (k, "hyLate"))     hyLate = v;
    else { fprintf (ferr, "ERROR: unknown hybrid key %s\n", k); exit (1); }
  }
  if (got != EOF || ferror (fp)) hy_die ("hybrid.params not read in full");
  fclose (fp);
#if _MPI   // whatever a rank has read, all go on with rank 0's values
  int * vi[] = {&hyMode, &hyCap, &hyFar, &hyEvery, &hyStepsMax, &hyPass};
  double * vd[] = {&hyRim, &hyCkpt, &hyRn0, &hyZn0, &hyN, &hyRmin, &hyRjStop, &hyDense, &hyLate};
  for (int k = 0; k < 6; k++) MPI_Bcast (vi[k], 1, MPI_INT, 0, MPI_COMM_WORLD);
  for (int k = 0; k < 9; k++) MPI_Bcast (vd[k], 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
  if (pid() == 0)
    fprintf (ferr, "hybrid: mode %d cap %d far %d N %g every %d rjstop %g\n",
	     hyMode, hyCap, hyFar, hyN, hyEvery, hyRjStop);
}


/** Basilisk ends in MPI_Finalize also after exit(1), and there a rank that leaves alone waits for the others for ever (src/exittest.c).
Registered at the start of main(), so it runs before that: any non-zero exit, ours or Basilisk's, takes the whole job down. */
void hy_on_exit (int status, void * arg) {
#if _MPI
  if (status) { fflush (NULL); MPI_Abort (MPI_COMM_WORLD, 1); }
#endif
}

/** All ranks must hold the same time, step and tracking state; a difference would not stop the solver, only spoil it. */
void hy_agree (void) {
#if _MPI
  double a[12] = {t, dt, tnext, tsnap, maxlevelLocal, g_rn, g_zn, g_zbase, g_rbase, hyClosed + 2*jetFormed + 4*drillArmed + 8*tipPinched, hyNextDense, hyIn + 100*hyIj}, b[24];
  int nan = 0;   // MPI_MAX may hide a NaN, so count those first
  for (int k = 0; k < 12; k++) { b[k] = a[k]; b[12 + k] = - a[k]; if (a[k] != a[k]) nan = 1; }
  MPI_Allreduce (MPI_IN_PLACE, &nan, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (nan) hy_die ("time, step or tracking state contains NaN");
  MPI_Allreduce (MPI_IN_PLACE, b, 24, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  for (int k = 0; k < 12; k++) if (b[k] != - b[12 + k]) {
    if (pid() == 0) fprintf (ferr, "hybrid: ranks differ in quantity %d: %.17g to %.17g, i %d\n", k, - b[12 + k], b[k], iter);
#ifndef HYONLYREPORT
    MPI_Barrier (MPI_COMM_WORLD); hy_die ("the ranks do not agree");
#endif
  }
#endif
}

void hy_state (bool write) {
  if (write) {
    if (pid() == 0) {
      FILE * fp = fopen ("hystate.new", "w"); if (!fp) hy_die ("cannot open hystate.new");
      fprintf (fp, "%d %d %d %d %d %d %d %d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", iter, hyLost, jetFormed, drillArmed, tipPinched, baseSeenOffAxis, hyClosed, hyIn, hyIj,
	       g_rn, g_zn, g_zfl, g_zbase, g_rbase, hyNextDense, hyNextLate);
      int bad = ferror (fp); if (fclose (fp)) bad = 1;
      if (bad || rename ("hystate.new", "hystate.tmp")) hy_die ("hystate.tmp not written; the checkpoint before it is kept");
    }
  }
  else {
    /* Rank 0 alone looks and reads, then tells the others, so that all take the same path. restart is renamed first, hystate second: after a
       kill between the two, the matching state is still in hystate.tmp. No hystate and no matching hystate.tmp: a first start. */
    double v[17]; for (int k = 0; k < 17; k++) v[k] = 0.;   // v[16]: found
    if (pid() == 0) {
      const char * names[2] = {"hystate", "hystate.tmp"}; int there = 0;
      for (int w = 0; w < 2 && !v[16]; w++) {
	errno = 0; FILE * fp = fopen (names[w], "r");
	if (!fp) { if (errno == ENOENT) continue; hy_die ("hystate is there but cannot be opened"); }
	if (w == 0) there = 1;
	int it = -1;
	if (fscanf (fp, "%d", &it) != 1) hy_die ("a hystate file cannot be read");   // empty, damaged or a disk error: a person decides
	if (it == iter) {
	  v[0] = it;
	  for (int k = 1; k < 16; k++) if (fscanf (fp, "%lf", &v[k]) != 1) hy_die ("hystate cannot be read in full");
	  v[16] = 1.;
	}
	fclose (fp);
	if (v[16] && w == 1 && rename ("hystate.tmp", "hystate")) hy_die ("cannot promote hystate.tmp");
      }
      if (!v[16] && there) hy_die ("no hystate belongs to this dump");
    }
#if _MPI
    MPI_Bcast (v, 17, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
    if (v[16]) {
      hyHave = 1;
      hyLost = v[1]; jetFormed = v[2]; drillArmed = v[3]; tipPinched = v[4]; baseSeenOffAxis = v[5]; hyClosed = v[6]; hyIn = v[7]; hyIj = v[8];
      g_rn = v[9]; g_zn = v[10]; g_zfl = v[11]; g_zbase = v[12]; g_rbase = v[13]; hyNextDense = v[14]; hyNextLate = v[15];
      if (pid() == 0) fprintf (ferr, "hystate restored: closed %d rn %g zn %g\n", hyClosed, g_rn, g_zn);
    }
  }
}

int hyLevel (double x, double y) {
  double hcap = L0/(double)(1 << hyCap), s, d;
  int cap = hyCap, lo = hyFar;
  if (!hyClosed) {
    if (g_rn <= 0.) return hyFar;
    d = sqrt (sq(x - g_zn) + sq(y));
    s = max(g_rn, d)/hyN;
    // cavity rim and pocket: never worse than the 5-cell collapse at Oh 0.030, which goes from L14 to L15 at r_n = 0.0131
    if (d < hyDnear) lo = max(lo, hyCap - (g_rn > hyRim ? 2 : 1));
  }
  else {
    if (g_zbase < -900.) return hyFar;
    d = sqrt (sq(x - g_zbase) + sq(y));
    double R = max(2.5*g_rbase, hyRmin);
    s = hcap + max(0., d - R)/hyN;
    if (x < g_zbase - hyBuf) cap = hyCap - 1;   // same physical distance in every run
  }
  int L = lo;
  while (L < cap && L0/(double)(1 << L) > s*(1. + 1e-9)) L++;
  return min(L, cap);
}

int hyMLFun (double x, double y, double z) { return hyLevel (x, y); }

/** Enforced level: the whole neck band d < 2 r_n (before closure) and the
band round the jet base plane (after closure) sit ON the rule, not below it. */
int hyMINFun (double x, double y, double z) {
  if (!hyClosed) {
    if (g_rn > 0. && sq(x - g_zn) + sq(y) < sq(2.*g_rn)) return hyLevel (x, y);
  }
  else if (g_zbase > -900. && fabs(x - g_zbase) < 24.*L0/(double)(1 << hyCap)
	   && y < 1.5*max(g_rbase, 0.001))
    return hyLevel (x, y);
  return 0;
}

/** Smallest facet radius of the main liquid: an interior minimum, followed
from step to step. gasBelow = pure cells of the OUTER gas still found under the
neck (computed by the probe); closure = that connection lost on three
consecutive steps. */
void hy_neck (scalar dtag, int MainPhase, double zbase, long gasBelow) {
  // the first probe after a resume sees the checkpoint's own surface again: it must not add to the count
  static int seen = 0; int again = hyHave && !seen; seen = 1;
  if (hyClosed) { g_rn = -1.; return; }
  if (g_rn > 0. && g_rn < 0.01) {
    // closed = no pure outer gas under the neck AND a cell on the axis beside the neck whose reconstructed liquid covers its whole
    // axis edge, three steps running (a gas thread thinner than half a cell, f > 0.5, stays open)
    long across = 0; double wn = max(4.*g_rn, 8.*L0/(double)(1 << hyCap));
    if (g_zfl > -900.) wn = min(wn, 0.5*(g_zn - g_zfl));   // never down to the liquid under the cavity floor
    foreach (reduction(+:across))
      if (y < Delta && fabs(x - g_zn) < wn && f[] > 1e-6) {
	if (f[] >= 1.) across++;
	else {
	  coord n = interface_normal (point, f);
	  double al = plane_alpha (f[], n);
	  if (0.5*fabs(n.x) - 0.5*n.y <= al) across++;   // both ends of the edge y = 0 lie in the liquid
	}
      }
    if (!again) hyLost = (gasBelow == 0 && across > 0) ? hyLost + 1 : 0;
    if (hyLost >= 3) {
      hyClosed = 1; hyNew = 1; g_rn = -1.;
      if (pid() == 0) fprintf (ferr, "hybrid: closed at i %d t %.10f zn %g zbase %g\n", iter, t, g_zn, zbase);
      return;
    }
    if (hyLost) { hyEdge = 2; return; } // keep the last valid neck, no new sample
  }
  // cavity floor g_zfl = zbase only while that lies below the neck. Once the throat is about a cell wide it holds no pure gas, and the
  // probe's base jumps above it: the window must not follow, or it would leave the neck before it has closed.
  // The floor itself moves by less than a cell per step (coarsest cell there 0.0012), so a larger step is such a jump, however small.
  if (zbase > -900. && (g_zn < -900. || zbase < g_zn - 0.002) && (g_zfl < -900. || fabs (zbase - g_zfl) < 0.0015)) g_zfl = zbase;
  if (g_zfl < -900. && g_zn < -900.) { hyEdge = 2; return; }
  double lo = g_zfl + 0.012, hi = g_zfl + 0.12;
  if (g_zn > -900.) { lo = max(g_zfl + 0.008, g_zn - 0.008);   // no floor known (-1000): centred on the neck
    hi = g_zn + 0.012; }
  double rmin = HUGE, zmin = HUGE;
  foreach (reduction(min:rmin))
    if (f[] > 1e-6 && f[] < 1. - 1e-6 && dtag[] == MainPhase && x > lo && x < hi && y < 0.2) {
      coord n = interface_normal (point, f), s[2];
      double al = plane_alpha (f[], n);
      if (facets (n, al, s) == 2)
	for (int e = 0; e < 2; e++)
	  if (y + s[e].y*Delta < rmin) rmin = y + s[e].y*Delta;
    }
  int lneck = 100;
  foreach (reduction(min:zmin) reduction(min:lneck))
    if (f[] > 1e-6 && f[] < 1. - 1e-6 && dtag[] == MainPhase && x > lo && x < hi && y < 0.2) {
      coord n = interface_normal (point, f), s[2];
      double al = plane_alpha (f[], n);
      if (facets (n, al, s) == 2)
	for (int e = 0; e < 2; e++)
	  if (y + s[e].y*Delta <= rmin) {
	    if (x + s[e].x*Delta < zmin) zmin = x + s[e].x*Delta;
	    if (level < lneck) lneck = level;
	  }
    }
  hyEdge = 2;                         // 2 = no facet found: old radius kept, row not a measurement
  // a facet that touches the axis is no neck radius: keep the last positive one, or the closure test would switch itself off
  if (rmin < HUGE && rmin > 1e-9) {
    g_rn = rmin; g_zn = zmin; g_lneck = lneck;
    double hc = L0/(double)(1 << lneck);
    hyEdge = zmin < lo + 2.*hc || zmin > hi - 2.*hc;   // flag, written to hylog
  }
}

/** Collect rank-local doubles on rank 0 and append them to fp. */
void hy_gather (FILE * fp, Array * a, int width) {
  int n = a->len/sizeof(double);
#if _MPI
  int np = npe(), * c = NULL, * o = NULL, tot = 0; double * b = NULL;
  if (pid() == 0) { c = malloc (np*sizeof(int)); o = malloc (np*sizeof(int)); }
  MPI_Gather (&n, 1, MPI_INT, c, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (pid() == 0) {
    for (int k = 0; k < np; k++) { o[k] = tot; tot += c[k]; }
    b = malloc ((tot + 1)*sizeof(double));
  }
  MPI_Gatherv (a->p, n, MPI_DOUBLE, b, c, o, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  if (pid() == 0) {
    int nr = tot/width; fwrite (&nr, sizeof(int), 1, fp); fwrite (b, sizeof(double), tot, fp);
    free (b); free (c); free (o);
  }
#else
  int nr = n/width; fwrite (&nr, sizeof(int), 1, fp); fwrite (a->p, sizeof(double), n, fp);
#endif
}

/** Record: int i, closed; double t, xc, rc; then int nf + nf*(z1 r1 z2 r2),
int nc + nc*(z r Delta f uz ur) (+-16 cells round the neck or base plane). */
void hy_surface (void) {
  double xc = hyClosed ? g_zbase : g_zn, rc = hyClosed ? g_rbase : g_rn;
  if (xc < -900.) return;
  Array * a = array_new(), * c = array_new();
  foreach (serial) {
    if (f[] > 1e-6 && f[] < 1. - 1e-6 && y < 0.15 && fabs(x - xc) < 0.15) {
      coord n = interface_normal (point, f), s[2];
      double al = plane_alpha (f[], n);
      if (facets (n, al, s) == 2) {
	double q[4] = {x + s[0].x*Delta, y + s[0].y*Delta, x + s[1].x*Delta, y + s[1].y*Delta};
	array_append (a, q, sizeof(q));
      }
    }
    if (fabs(x - xc) < 16.*Delta && y < 1.6*max(rc, 0.0005)) {
      double q[6] = {x, y, Delta, f[], u.x[], u.y[]};
      array_append (c, q, sizeof(q));
    }
  }
  static FILE * fp = NULL;
  if (pid() == 0) {
    if (!fp) {   // one file per start: a frame cut off by a kill can only be the last one of its file
      char name[80]; int k = 0;
      do { sprintf (name, "surface-%d-%d.bin", iter, k++); fp = fopen (name, "rb"); if (fp) fclose (fp); } while (fp);
      fp = fopen (name, "wb");
      if (!fp) hy_die ("cannot open the surface file");
    }
    int h[2] = {iter, hyClosed}; double d[3] = {t, xc, rc};
    fwrite (h, sizeof(int), 2, fp); fwrite (d, sizeof(double), 3, fp);
  }
  hy_gather (fp, a, 4); hy_gather (fp, c, 6);
  if (pid() == 0 && (fflush (fp) || ferror (fp))) hy_die ("surface file not written");
  array_free (a); array_free (c);
}

