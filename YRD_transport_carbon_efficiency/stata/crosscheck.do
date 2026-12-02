* Stata cross-check of the main model in 05_models.py
* Requires Stata 15+ and xsmle (ssc install xsmle). Use the archived data or run run_all.py first, with the
* working directory set to the repository root:  do stata/crosscheck.do
* xsmle with "fe type(both)" and no leeyu option uses the same direct approach as
* src/spatial.py, so coefficients and standard errors can be compared with the main SDM estimates.
* Effect standard errors are simulated in both programs and will differ in the 3rd decimal.

clear all
set more off

use "data/W_contiguity.dta", clear
mkmat w1-w26, matrix(W)

use "data/panel.dta", clear
foreach v in TCEE TSE TVE Gov BU Ind Ret Env {
    gen ln`v' = ln(`v')
}
xtset code year
sort year code          // same order as the rows of W (ascending administrative code)

local X lnGov lnBU lnInd lnRet lnEnv

foreach y in lnTCEE lnTSE lnTVE {
    xsmle `y' `X', fe type(both) wmat(W) model(sdm) nolog effects nsim(2000)
}

* specification tests for lnTCEE
xsmle lnTCEE `X', fe type(both) wmat(W) model(sdm) nolog
estimates store sdm
test [Wx]lnGov [Wx]lnBU [Wx]lnInd [Wx]lnRet [Wx]lnEnv
xsmle lnTCEE `X', fe type(both) wmat(W) model(sar) nolog
estimates store sar
xsmle lnTCEE `X', fe type(both) emat(W) model(sem) nolog
estimates store sem
lrtest sdm sar
lrtest sdm sem
