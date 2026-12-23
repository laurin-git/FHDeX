#include "multispec_functions.H"
#include "common_functions.H"

// FIXME: Fill ghost cells

void DiffusiveMassFluxdiv(const MultiFab& rho,
              const MultiFab& rhotot,
              MultiFab& molarconc,
              const MultiFab& rhoWchi,
              const MultiFab& Gamma,
              MultiFab& diff_mass_fluxdiv,
              std::array< MultiFab, AMREX_SPACEDIM >& diff_mass_flux,
              const Geometry& geom)
{

    BL_PROFILE_VAR("DiffusiveMassFluxdiv()",DiffusiveMassFluxdiv);

    // compute the face-centered flux (each direction: cells+1 faces while
    // cells contain interior+2 ghost cells)
    DiffusiveMassFlux(rho,rhotot,molarconc,rhoWchi,Gamma,diff_mass_flux,geom);

    // compute divergence of determinstic flux
    ComputeDiv(diff_mass_fluxdiv,diff_mass_flux,0,0,nspecies,geom,0);  // increment = 0

}

void DiffusiveMassFlux(const MultiFab& rho,
               const MultiFab& rhotot,
               MultiFab& molarconc,
               const MultiFab& rhoWchi,
               const MultiFab& Gamma,
               std::array< MultiFab, AMREX_SPACEDIM >& diff_mass_flux,
               const Geometry& geom)
{

    BL_PROFILE_VAR("DiffusiveMassFlux()",DiffusiveMassFlux);

    int i;
    BoxArray ba = rho.boxArray();
    DistributionMapping dmap = rho.DistributionMap();
    int nspecies = rho.nComp();
    int nspecies2 = nspecies*nspecies;

    [[maybe_unused]] const Real* dx = geom.CellSize();

    // build local face-centered multifab with nspecies^2 component, zero ghost cells
    std::array< MultiFab, AMREX_SPACEDIM > rhoWchi_face;    // rho*W*chi*Gamma
    std::array< MultiFab, AMREX_SPACEDIM > Gamma_face;      // Gamma-matrix

    for (int d=0; d<AMREX_SPACEDIM; ++d) {
        rhoWchi_face[d].define(convert(ba,nodal_flag_dir[d]), dmap, nspecies2, 0);
        Gamma_face[d]  .define(convert(ba,nodal_flag_dir[d]), dmap, nspecies2, 0);
    }

    // compute face-centered rhoWchi from cell-centered values
    AverageCCToFace(rhoWchi, rhoWchi_face, 0, nspecies2, SPEC_BC_COMP, geom);

    // calculate face-centrered grad(molarconc)
    ComputeGrad(molarconc, diff_mass_flux, 0, 0, nspecies, SPEC_BC_COMP, geom);

    // compute face-centered Gama from cell-centered values
    AverageCCToFace(Gamma, Gamma_face, 0, nspecies2, SPEC_BC_COMP, geom);

    // compute Gama*grad(molarconc): Gama is nspecies^2 matrix; grad(x) is
    // nspecies component vector
    for(i=0; i<AMREX_SPACEDIM; i++) {
        MatvecMul(diff_mass_flux[i], Gamma_face[i]);
    }

    if (use_flory_huggins == 1) {
        if (fh_wellbalanced_ideal == 1) {
            ComputeFHIdealWellBalanced(molarconc,diff_mass_flux,geom);
        }
        ComputeFHHigherOrderTerm(molarconc,diff_mass_flux,geom);
    } else if (use_multiphase == 1) {
        ComputeHigherOrderTerm(molarconc,diff_mass_flux,geom);
    }

    if (is_nonisothermal) {
        //
        //
        //
    }

    if (barodiffusion_type > 0) {
        //
        //
        //
    }

    // compute -rhoWchi * (Gamma*grad(x) + ... ) on faces
    for(i=0;i<AMREX_SPACEDIM;i++) {
        MatvecMul(diff_mass_flux[i], rhoWchi_face[i]);
    }

    // If there are walls with zero-flux boundary conditions
    ZeroEdgevalWalls(diff_mass_flux, geom, 0, nspecies);

    //correct fluxes to ensure mass conservation to roundoff
    if (correct_flux==1 && (nspecies > 1)) {
        CorrectionFlux(rho,rhotot,diff_mass_flux);
    }

}

void ComputeHigherOrderTerm(MultiFab& molarconc,
                            std::array<MultiFab,AMREX_SPACEDIM>& diff_mass_flux,
                            const Geometry& geom)
{

    BoxArray ba = molarconc.boxArray();
    DistributionMapping dmap = molarconc.DistributionMap();
    const GpuArray<Real, AMREX_SPACEDIM> dx = geom.CellSizeArray();

    //    if (dx[0] != dx[1]) {
    if (std::abs(dx[0]-dx[1]) > 1.e-14*dx[0] ){
        Abort("ComputeHigherOrderTerm needs dx=dy=dz");
    }
#if (AMREX_SPACEDIM == 3)
    //    if (dx[0] != dx[2]) {
    if (std::abs(dx[0]-dx[2]) > 1.e-14*dx[0] ){
        Abort("ComputeHigherOrderTerm needs dx=dy=dz");
    }
#endif

    Vector<int> bc_lo(AMREX_SPACEDIM);
    Vector<int> bc_hi(AMREX_SPACEDIM);

    // compute mathematical boundary conditions
    BCPhysToMath(SPEC_BC_COMP,bc_lo,bc_hi); // fix for mole fractions

    // Physical Domain
    Box dom(geom.Domain());

    MultiFab laplacian(ba, dmap, nspecies, 1);

    Real dxinv = 1./dx[0];
    [[maybe_unused]] Real twodxinv = 2.*dxinv;
    [[maybe_unused]] Real sixth = 1./6.;
    Real twelveinv = 1./12.;

    for ( MFIter mfi(laplacian,TilingIfNotGPU()); mfi.isValid(); ++mfi ) {

        const Box& bx = mfi.growntilebox(1);

        const Array4<Real>& lap = laplacian.array(mfi);

        const Array4<Real const>& phi = molarconc.array(mfi);

        amrex::ParallelFor(bx, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
#if (AMREX_SPACEDIM == 2)
            lap(i,j,k,n) = ( phi(i+1,j-1,k,n)-2.*phi(i,j-1,k,n)+phi(i-1,j-1,k,n) + phi(i-1,j+1,k,n)-2.*phi(i-1,j,k,n)+phi(i-1,j-1,k,n) ) * (sixth*dxinv*dxinv)
                + 4.*( phi(i+1,j,k,n)-2.*phi(i,j,k,n)+phi(i-1,j,k,n) + phi(i,j+1,k,n)-2.*phi(i,j,k,n)+phi(i,j-1,k,n) ) * (sixth*dxinv*dxinv)
                + ( phi(i+1,j+1,k,n)-2.*phi(i,j+1,k,n)+phi(i-1,j+1,k,n) + phi(i+1,j+1,k,n)-2.*phi(i+1,j,k,n)+phi(i+1,j-1,k,n) ) * (sixth*dxinv*dxinv);
#elif (AMREX_SPACEDIM == 3)
            lap(i,j,k,n) = ( phi(i-1,j+1,k+1,n)+ phi(i+1,j+1,k+1,n) + phi(i+1,j-1,k+1,n) + phi(i-1,j-1,k+1,n) +
                 2.*phi(i,j+1,k+1,n)+ 2.*phi(i-1,j,k+1,n)+2.*phi(i+1,j,k+1,n) + 2.*phi(i,j-1,k+1,n) +
                  2.*phi(i-1,j+1,k,n)+2.*phi(i+1,j+1,k,n)-32.*phi(i,j,k,n)+2.*phi(i-1,j-1,k,n)+2.*phi(i+1,j-1,k,n)
                  + phi(i-1,j+1,k-1,n)+ phi(i+1,j+1,k-1,n) + phi(i+1,j-1,k-1,n) + phi(i-1,j-1,k-1,n) +
                 2.*phi(i,j+1,k-1,n)+ 2.*phi(i-1,j,k-1,n)+2.*phi(i+1,j,k-1,n) + 2.*phi(i,j-1,k-1,n))
                * (twelveinv*dxinv*dxinv);
#endif
        });
    }

    for ( MFIter mfi(molarconc,TilingIfNotGPU()); mfi.isValid(); ++mfi ) {

        AMREX_D_TERM(const Array4<Real> & fluxx = diff_mass_flux[0].array(mfi);,
                     const Array4<Real> & fluxy = diff_mass_flux[1].array(mfi);,
                     const Array4<Real> & fluxz = diff_mass_flux[2].array(mfi););

        const Array4<Real const>& phi = molarconc.array(mfi);

        const Array4<Real>& lap = laplacian.array(mfi);

        AMREX_D_TERM(const Box & bx_x = mfi.nodaltilebox(0);,
                     const Box & bx_y = mfi.nodaltilebox(1);,
                     const Box & bx_z = mfi.nodaltilebox(2););

#if (AMREX_SPACEDIM == 2)

        amrex::ParallelFor(bx_x, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            Real phiavg = 0.5*(amrex::max(amrex::min(phi(i,j,k,n),1.),0.) + amrex::max(amrex::min(phi(i-1,j,k,n),1.),0.));
            fluxx(i,j,k,n) = fluxx(i,j,k,n) - 0.5* kc_tension*phiavg*( lap(i,j,k,n)-lap(i-1,j,k,n) ) * dxinv;
        },
                           bx_y, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            Real phiavg = 0.5*(amrex::max(amrex::min(phi(i,j,k,n),1.),0.) + amrex::max(amrex::min(phi(i,j-1,k,n),1.),0.));
            fluxy(i,j,k,n) = fluxy(i,j,k,n) - 0.5* kc_tension*phiavg*( lap(i,j,k,n)-lap(i,j-1,k,n) ) * dxinv;
        });

#elif (AMREX_SPACEDIM == 3)


        amrex::ParallelFor(bx_x, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            Real phiavg = 0.5*(amrex::max(amrex::min(phi(i,j,k,n),1.),0.) + amrex::max(amrex::min(phi(i-1,j,k,n),1.),0.));
            fluxx(i,j,k,n) = fluxx(i,j,k,n) - 0.5* kc_tension*phiavg*( lap(i,j,k,n)-lap(i-1,j,k,n) ) * dxinv;
        },
                           bx_y, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            Real phiavg = 0.5*(amrex::max(amrex::min(phi(i,j,k,n),1.),0.) + amrex::max(amrex::min(phi(i,j-1,k,n),1.),0.));
            fluxy(i,j,k,n) = fluxy(i,j,k,n) - 0.5*kc_tension*phiavg*( lap(i,j,k,n)-lap(i,j-1,k,n) ) * dxinv;
        },
                           bx_z, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            Real phiavg = 0.5*(amrex::max(amrex::min(phi(i,j,k,n),1.),0.) + amrex::max(amrex::min(phi(i,j,k-1,n),1.),0.));
            fluxz(i,j,k,n) = fluxz(i,j,k,n) -0.5*kc_tension* phiavg*( lap(i,j,k,n)-lap(i,j,k-1,n) ) * dxinv;
        });

#endif

        // boundary conditions
        if (bc_lo[0] == BCType::foextrap || bc_lo[0] == BCType::ext_dir || bc_lo[0] == SPEC_CONTACT_BC) {
            if (bx_x.smallEnd(0) <= dom.smallEnd(0)) {
                int lo = dom.smallEnd(0);
                amrex::ParallelFor(bx_x, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (i == lo) {
                        fluxx(i,j,k,n) = 0.;
                    }
                });
            }
        }
        if (bc_hi[0] == BCType::foextrap || bc_hi[0] == BCType::ext_dir || bc_hi[0] == SPEC_CONTACT_BC) {
            if (bx_x.bigEnd(0) >= dom.bigEnd(0)+1) {
                int hi = dom.bigEnd(0)+1;
                amrex::ParallelFor(bx_x, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (i == hi) {
                        fluxx(i,j,k,n) = 0.;
                    }
                });
            }
        }
        if (bc_lo[1] == BCType::foextrap || bc_lo[1] == BCType::ext_dir || bc_lo[1] == SPEC_CONTACT_BC) {
            if (bx_y.smallEnd(1) <= dom.smallEnd(1)) {
                int lo = dom.smallEnd(1);
                amrex::ParallelFor(bx_y, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (j == lo) {
                        fluxy(i,j,k,n) = 0.;
                    }
                });
            }
        }
        if (bc_hi[1] == BCType::foextrap || bc_hi[1] == BCType::ext_dir || bc_hi[1] == SPEC_CONTACT_BC) {
            if (bx_y.bigEnd(1) >= dom.bigEnd(1)+1) {
                int hi = dom.bigEnd(1)+1;
                amrex::ParallelFor(bx_y, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (j == hi) {
                        fluxy(i,j,k,n) = 0.;
                    }
                });
            }
        }

#if (AMREX_SPACEDIM == 3)
        if (bc_lo[2] == BCType::foextrap || bc_lo[2] == BCType::ext_dir || bc_lo[2] == SPEC_CONTACT_BC) {
            if (bx_z.smallEnd(2) <= dom.smallEnd(2)) {
                int lo = dom.smallEnd(2);
                amrex::ParallelFor(bx_z, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (k == lo) {
                        fluxz(i,j,k,n) = 0.;
                    }
                });
            }
        }
        if (bc_hi[2] == BCType::foextrap || bc_hi[2] == BCType::ext_dir || bc_hi[2] == SPEC_CONTACT_BC) {
            if (bx_z.bigEnd(2) >= dom.bigEnd(2)+1) {
                int hi = dom.bigEnd(2)+1;
                amrex::ParallelFor(bx_z, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (k == hi) {
                        fluxz(i,j,k,n) = 0.;
                    }
                });
            }
        }
#endif
    }
}
// Computes the gradient-energy part of the Flory-Huggins chemical potential,
//   kappa_lap(n) = sum_m fh_kappa(n,m) * L x_m ,
// on growntilebox(1), where L is the 27-point (3D) / 9-point (2D) isotropic Laplacian.
// Ghost cells of x are filled here (periodic + MultiFabPhysBCFH with bc_frac = 1.0), so
// x needs at least 2 ghost cells and kappa_lap at least 1.
// This is the single definition of the discrete chemical potential used by BOTH the
// diffusive mass flux (ComputeFHHigherOrderTerm) and the reversible (Korteweg) momentum
// force (ComputeDivFHReversibleStress); keeping them identical makes the discrete
// equilibrium (constant chemical potential) force-free.
void ComputeFHKappaLaplacian(MultiFab& molarconc,
                             MultiFab& laplacian,
                             const Geometry& geom)
{
    const GpuArray<Real, AMREX_SPACEDIM> dx = geom.CellSizeArray();

    if (std::abs(dx[0]-dx[1]) > 1.e-14*dx[0] ){
        Abort("ComputeFHKappaLaplacian needs dx=dy=dz");
    }
#if (AMREX_SPACEDIM == 3)
    if (std::abs(dx[0]-dx[2]) > 1.e-14*dx[0] ){
        Abort("ComputeFHKappaLaplacian needs dx=dy=dz");
    }
#endif
    if (molarconc.nGrow() < 2 || laplacian.nGrow() < 1) {
        Abort("ComputeFHKappaLaplacian needs >= 2 ghost cells in x and >= 1 in kappa_lap");
    }

    // fill conc ghost cells
    molarconc.FillBoundary(geom.periodicity());

    // The Laplacian treats the ghost value as a cell centre one dx from the first interior cell, so the
    // imposed normal derivative needs the full dx (0.5 would halve cos(theta) at the wall).
    Real bc_fraction = 1.0;
    MultiFabPhysBCFH(molarconc, geom, 0, nspecies, bc_fraction);

    Real dxinv = 1./dx[0];

    [[maybe_unused]] Real twodxinv = 2.*dxinv;
    [[maybe_unused]] Real sixth = 1./6.;
    [[maybe_unused]] Real third = 1./3.;
    [[maybe_unused]] Real twelveinv = 1./12.;

    [[maybe_unused]] Real one44inv = 1./144.;

    for ( MFIter mfi(laplacian,TilingIfNotGPU()); mfi.isValid(); ++mfi ) {

        const Box& bx = mfi.growntilebox(1);

        const Array4<Real>& lap = laplacian.array(mfi);

        const Array4<Real const>& phi = molarconc.array(mfi);

        amrex::ParallelFor(bx, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
#if (AMREX_SPACEDIM == 2)
//            lap(i,j,k,n) = ( phi(i+1,j-1,k,n)-2.*phi(i,j-1,k,n)+phi(i-1,j-1,k,n) + phi(i-1,j+1,k,n)-2.*phi(i-1,j,k,n)+phi(i-1,j-1,k,n) ) * (sixth*dxinv*dxinv)
//                + 4.*( phi(i+1,j,k,n)-2.*phi(i,j,k,n)+phi(i-1,j,k,n) + phi(i,j+1,k,n)-2.*phi(i,j,k,n)+phi(i,j-1,k,n) ) * (sixth*dxinv*dxinv)
//                + ( phi(i+1,j+1,k,n)-2.*phi(i,j+1,k,n)+phi(i-1,j+1,k,n) + phi(i+1,j+1,k,n)-2.*phi(i+1,j,k,n)+phi(i+1,j-1,k,n) ) * (sixth*dxinv*dxinv);
            lap(i,j,k,n) = (phi(i-1,j-1,k,n) + phi(i,j-1,k,n) + phi(i+1,j-1,k,n) + phi(i-1,j,k,n) - 8.*phi(i,j,k,n) + phi(i+1,j,k,n)
                         +  phi(i-1,j+1,k,n) + phi(i,j+1,k,n) + phi(i+1,j+1,k,n)) * (third*dxinv*dxinv);
#if 0
            lap(i,j,k,n) = (phi(i-1,j-1,k,n) + 4.*phi(i,j-1,k,n) + phi(i+1,j-1,k,n) + 4.* phi(i-1,j,k,n) - 20.*phi(i,j,k,n) +  4.*phi(i+1,j,k,n)
                         +  phi(i-1,j+1,k,n) + 4.*phi(i,j+1,k,n) + phi(i+1,j+1,k,n)) * (sixth*dxinv*dxinv);
#endif
#elif (AMREX_SPACEDIM == 3)
#if 0
            lap(i,j,k,n) =
                 (phi(i+1,j,k,n)+ phi(i-1,j,k,n)+phi(i,j+1,k,n) + phi(i,j-1,k,n) +
                  phi(i,j,k+1,n)+ phi(i,j,k-1,n) - 6.*phi(i,j,k,n))
                * (dxinv*dxinv);
#endif
#if 0
            lap(i,j,k,n) = ( phi(i-1,j+1,k+1,n) + phi(i+1,j+1,k+1,n) + phi(i+1,j-1,k+1,n) +  phi(i-1,j-1,k+1,n) +
                          2.*phi(i,j+1,k+1,n)+ 2.*phi(i-1,j,k+1,n)+ 2.*phi(i+1,j,k+1,n) + 2.*phi(i,j-1,k+1,n) +
                          2.*phi(i-1,j+1,k,n)+2.* phi(i+1,j+1,k,n)-32.*phi(i,j,k,n)+2.*      phi(i-1,j-1,k,n)+2.*phi(i+1,j-1,k,n)
                           + phi(i-1,j+1,k-1,n)+  phi(i+1,j+1,k-1,n) + phi(i+1,j-1,k-1,n) +  phi(i-1,j-1,k-1,n) +
                          2.*phi(i,j+1,k-1,n)+ 2.*phi(i-1,j,k-1,n)+2.* phi(i+1,j,k-1,n) + 2.*phi(i,j-1,k-1,n))
                * (twelveinv*dxinv*dxinv);
#endif
#if 1
            lap(i,j,k,n) = ( 3.*( phi(i-1,j+1,k+1,n) + phi(i+1,j+1,k+1,n) + phi(i+1,j-1,k+1,n) +  phi(i-1,j-1,k+1,n) +
                                + phi(i-1,j+1,k-1,n)+  phi(i+1,j+1,k-1,n) + phi(i+1,j-1,k-1,n) +  phi(i-1,j-1,k-1,n)) +
                           18.* ( phi(i,j+1,k+1,n)+ phi(i-1,j,k+1,n)+ phi(i+1,j,k+1,n) + phi(i,j-1,k+1,n) +
                                  phi(i-1,j+1,k,n)+ phi(i+1,j+1,k,n)+ phi(i-1,j-1,k,n) + phi(i+1,j-1,k,n) +
                                  phi(i,j+1,k-1,n)+ phi(i-1,j,k-1,n)+ phi(i+1,j,k-1,n) + phi(i,j-1,k-1,n))+
                           60. * (phi(i-1,j,k,n)+   phi(i+1,j,k,n)+   phi(i,j-1,k,n) +   phi(i,j+1,k,n) + phi(i,j,k-1,n) + phi(i,j,k+1,n))
                            -600.*phi(i,j,k,n))
                * (one44inv*dxinv*dxinv);
#endif
#endif
        });

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
             Array1D<Real,0,MAX_SPECIES-1>   kappa_lap;
             for (int n=0; n<nspecies; n++){
                kappa_lap(n)=0;
             }
             for (int n=0; n<nspecies; n++){
                for (int m=0; m<nspecies; m++){
                   kappa_lap(n)+= fh_kappa(n,m)*lap(i,j,k,m);
                }
             }
             for (int n=0; n<nspecies; n++){
                lap(i,j,k,n) = kappa_lap(n);
             }
        });
    }
}

// Well-balanced ideal-mixing term of the Flory-Huggins driving force
// (fh_wellbalanced_ideal = 1).
//
// With Gamma_nm = Nbar*(w_n*chi_nm + delta_nm/N_n), the Gamma*grad(x) term discretizes the
// ideal-mixing part of the driving force as avg(Nbar)/N_n * G x_n. The chi part,
// avg(Nbar w_n) chi_nm G x_m, and the gradient-energy part, avg(Nbar w_n) G(mu_kappa_n)
// (ComputeFHHigherOrderTerm), both carry the face weight W_n = avg(Nbar w_n). The ideal part
// is the only one not of the form W_n * G(potential), so no momentum force can balance
// the mass flux exactly at its discrete equilibrium. The two ideal forms agree to O(dx^2)
// but differ by an anisotropic cubic term, -(dx^2/12) sum_i e_i (d_i ln x)^3.
//
// This routine replaces the ideal part on every face where both x_n > fraction_tolerance:
//
//   avg(Nbar)/N_n * G x_n   -->   W_n/N_n * G(ln x_n) ,
//
// so the total driving force becomes W_n * G( ln(x_n)/N_n + sum_m chi_nm x_m + mu_kappa_n ),
// i.e. exactly a weighted gradient of the discrete chemical potential. Its linearization
// about a uniform state is unchanged. Must be called after the Gamma*grad(x) product and
// before the wall fluxes are zeroed (ComputeFHHigherOrderTerm), with massfrac carrying the
// same ghost values that were used for grad(x).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real FHIdealWellBalancedCorrection (Real xm, Real xp, Real Nbarm, Real Nbarp,
                                    Real Ninv, Real tol)
{
    if (xm <= tol || xp <= tol) return 0.;
    Real W = 0.5*( amrex::max(amrex::min(xp,1.),0.)*Nbarp
                 + amrex::max(amrex::min(xm,1.),0.)*Nbarm );
    return Ninv*( W*FHLogDifference(xm,xp) - 0.5*(Nbarm+Nbarp)*(xp-xm) );
}

void ComputeFHIdealWellBalanced(const MultiFab& massfrac,
                                std::array<MultiFab,AMREX_SPACEDIM>& diff_mass_flux,
                                const Geometry& geom)
{
    BL_PROFILE_VAR("ComputeFHIdealWellBalanced()",ComputeFHIdealWellBalanced);

    if (massfrac.nGrow() < 1) {
        Abort("ComputeFHIdealWellBalanced needs >= 1 ghost cell in massfrac");
    }

    const GpuArray<Real, AMREX_SPACEDIM> dx = geom.CellSizeArray();
    AMREX_D_TERM(const Real dxinv = 1./dx[0];,
                 const Real dyinv = 1./dx[1];,
                 const Real dzinv = 1./dx[2];);

    const int nspec = nspecies;
    const Real tol = fraction_tolerance;
    GpuArray<Real,MAX_SPECIES> Ninv;
    for (int n=0; n<nspec; ++n) {
        Ninv[n] = 1./fh_monomers[n];
    }

    // total monomer count Nbar, as in ComputeFHGammaLocal
    MultiFab TotMono(massfrac.boxArray(), massfrac.DistributionMap(), 1, 1);

    for ( MFIter mfi(TotMono,TilingIfNotGPU()); mfi.isValid(); ++mfi ) {

        const Box& bx = mfi.growntilebox(1);

        const Array4<Real>& Nbar = TotMono.array(mfi);
        const Array4<Real const>& x = massfrac.array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            GpuArray<Real,MAX_SPECIES> Wn;
            for (int n=0; n<nspec; n++){
                Wn[n] = x(i,j,k,n);
            }
            Real nbarloc;
            GetMonomerTot(Wn,fh_monomers,nbarloc,nspec);
            Nbar(i,j,k) = nbarloc;
        });
    }

    for ( MFIter mfi(massfrac,TilingIfNotGPU()); mfi.isValid(); ++mfi ) {

        const Array4<Real const>& x    = massfrac.array(mfi);
        const Array4<Real const>& Nbar = TotMono.array(mfi);

        AMREX_D_TERM(const Array4<Real> & fluxx = diff_mass_flux[0].array(mfi);,
                     const Array4<Real> & fluxy = diff_mass_flux[1].array(mfi);,
                     const Array4<Real> & fluxz = diff_mass_flux[2].array(mfi););

        AMREX_D_TERM(const Box & bx_x = mfi.nodaltilebox(0);,
                     const Box & bx_y = mfi.nodaltilebox(1);,
                     const Box & bx_z = mfi.nodaltilebox(2););

        amrex::ParallelFor(bx_x, nspec, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            fluxx(i,j,k,n) += dxinv*FHIdealWellBalancedCorrection(x(i-1,j,k,n), x(i,j,k,n),
                                                                  Nbar(i-1,j,k), Nbar(i,j,k),
                                                                  Ninv[n], tol);
        });
        amrex::ParallelFor(bx_y, nspec, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            fluxy(i,j,k,n) += dyinv*FHIdealWellBalancedCorrection(x(i,j-1,k,n), x(i,j,k,n),
                                                                  Nbar(i,j-1,k), Nbar(i,j,k),
                                                                  Ninv[n], tol);
        });
#if (AMREX_SPACEDIM == 3)
        amrex::ParallelFor(bx_z, nspec, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            fluxz(i,j,k,n) += dzinv*FHIdealWellBalancedCorrection(x(i,j,k-1,n), x(i,j,k,n),
                                                                  Nbar(i,j,k-1), Nbar(i,j,k),
                                                                  Ninv[n], tol);
        });
#endif
    }
}

void ComputeFHHigherOrderTerm(MultiFab& molarconc,
                            std::array<MultiFab,AMREX_SPACEDIM>& diff_mass_flux,
                            const Geometry& geom)
{

    BoxArray ba = molarconc.boxArray();
    DistributionMapping dmap = molarconc.DistributionMap();
    const GpuArray<Real, AMREX_SPACEDIM> dx = geom.CellSizeArray();

    Vector<int> bc_lo(AMREX_SPACEDIM);
    Vector<int> bc_hi(AMREX_SPACEDIM);

    // compute mathematical boundary conditions
    BCPhysToMath(SPEC_BC_COMP,bc_lo,bc_hi); // fix for mole fractions

    // Physical Domain
    Box dom(geom.Domain());

    MultiFab laplacian(ba, dmap, nspecies, 1);
    MultiFab TotMono(ba, dmap, 1, 1);

    Real dxinv = 1./dx[0];

    // kappa-contracted Laplacian (fills molarconc ghost cells)
    ComputeFHKappaLaplacian(molarconc, laplacian, geom);

    for ( MFIter mfi(TotMono,TilingIfNotGPU()); mfi.isValid(); ++mfi ) {

        const Box& bx = mfi.growntilebox(1);

        const Array4<Real>& Nbar = TotMono.array(mfi);

        const Array4<Real const>& phi = molarconc.array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
             GpuArray<Real,MAX_SPECIES>   Wn;
             for (int n=0; n<nspecies; n++){
                Wn[n]=phi(i,j,k,n);
             }

             amrex::Real nbarloc;
             GetMonomerTot(Wn,fh_monomers,nbarloc,nspecies);

             Nbar(i,j,k) = nbarloc;
        });
    }

    for ( MFIter mfi(molarconc,TilingIfNotGPU()); mfi.isValid(); ++mfi ) {

        AMREX_D_TERM(const Array4<Real> & fluxx = diff_mass_flux[0].array(mfi);,
                     const Array4<Real> & fluxy = diff_mass_flux[1].array(mfi);,
                     const Array4<Real> & fluxz = diff_mass_flux[2].array(mfi););

        const Array4<Real const>& phi = molarconc.array(mfi);

        const Array4<Real>& lap = laplacian.array(mfi);
        const Array4<Real>& Nbar = TotMono.array(mfi);

        AMREX_D_TERM(const Box & bx_x = mfi.nodaltilebox(0);,
                     const Box & bx_y = mfi.nodaltilebox(1);,
                     const Box & bx_z = mfi.nodaltilebox(2););

#if (AMREX_SPACEDIM == 2)

        amrex::ParallelFor(bx_x, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            Real phiavg = 0.5*(amrex::max(amrex::min(phi(i,j,k,n),1.),0.)*Nbar(i,j,k) + amrex::max(amrex::min(phi(i-1,j,k,n),1.),0.)*Nbar(i-1,j,k));
            fluxx(i,j,k,n) = fluxx(i,j,k,n) +  phiavg*( lap(i,j,k,n)-lap(i-1,j,k,n) ) * dxinv;
        },
                           bx_y, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            Real phiavg = 0.5*(amrex::max(amrex::min(phi(i,j,k,n),1.),0.)*Nbar(i,j,k) + amrex::max(amrex::min(phi(i,j-1,k,n),1.),0.)*Nbar(i,j-1,k));
            fluxy(i,j,k,n) = fluxy(i,j,k,n) + phiavg*( lap(i,j,k,n)-lap(i,j-1,k,n) ) * dxinv;
        });

#elif (AMREX_SPACEDIM == 3)


        amrex::ParallelFor(bx_x, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            Real phiavg = 0.5*(amrex::max(amrex::min(phi(i,j,k,n),1.),0.)*Nbar(i,j,k) + amrex::max(amrex::min(phi(i-1,j,k,n),1.),0.)*Nbar(i-1,j,k));
            fluxx(i,j,k,n) = fluxx(i,j,k,n) + phiavg*( lap(i,j,k,n)-lap(i-1,j,k,n) ) * dxinv;
        },
                           bx_y, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            Real phiavg = 0.5*(amrex::max(amrex::min(phi(i,j,k,n),1.),0.)*Nbar(i,j,k) + amrex::max(amrex::min(phi(i,j-1,k,n),1.),0.)*Nbar(i,j-1,k));
            fluxy(i,j,k,n) = fluxy(i,j,k,n) + phiavg* ( lap(i,j,k,n)-lap(i,j-1,k,n) ) * dxinv;
        },
                           bx_z, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            Real phiavg = 0.5*(amrex::max(amrex::min(phi(i,j,k,n),1.),0.)*Nbar(i,j,k) + amrex::max(amrex::min(phi(i,j,k-1,n),1.),0.)*Nbar(i,j,k-1));
            fluxz(i,j,k,n) = fluxz(i,j,k,n) + phiavg*( lap(i,j,k,n)-lap(i,j,k-1,n) ) * dxinv;
        });

#endif

        // boundary conditions
        if (bc_lo[0] == BCType::foextrap || bc_lo[0] == BCType::ext_dir || bc_lo[0] == SPEC_CONTACT_BC) {
            if (bx_x.smallEnd(0) <= dom.smallEnd(0)) {
                int lo = dom.smallEnd(0);
                amrex::ParallelFor(bx_x, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (i == lo) {
                        fluxx(i,j,k,n) = 0.;
                    }
                });
            }
        }
        if (bc_hi[0] == BCType::foextrap || bc_hi[0] == BCType::ext_dir || bc_hi[0] == SPEC_CONTACT_BC) {
            if (bx_x.bigEnd(0) >= dom.bigEnd(0)+1) {
                int hi = dom.bigEnd(0)+1;
                amrex::ParallelFor(bx_x, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (i == hi) {
                        fluxx(i,j,k,n) = 0.;
                    }
                });
            }
        }
        if (bc_lo[1] == BCType::foextrap || bc_lo[1] == BCType::ext_dir || bc_lo[1] == SPEC_CONTACT_BC) {
            if (bx_y.smallEnd(1) <= dom.smallEnd(1)) {
                int lo = dom.smallEnd(1);
                amrex::ParallelFor(bx_y, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (j == lo) {
                        fluxy(i,j,k,n) = 0.;
                    }
                });
            }
        }
        if (bc_hi[1] == BCType::foextrap || bc_hi[1] == BCType::ext_dir || bc_hi[1] == SPEC_CONTACT_BC) {
            if (bx_y.bigEnd(1) >= dom.bigEnd(1)+1) {
                int hi = dom.bigEnd(1)+1;
                amrex::ParallelFor(bx_y, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (j == hi) {
                        fluxy(i,j,k,n) = 0.;
                    }
                });
            }
        }

#if (AMREX_SPACEDIM == 3)
        if (bc_lo[2] == BCType::foextrap || bc_lo[2] == BCType::ext_dir || bc_lo[2] == SPEC_CONTACT_BC) {
            if (bx_z.smallEnd(2) <= dom.smallEnd(2)) {
                int lo = dom.smallEnd(2);
                amrex::ParallelFor(bx_z, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (k == lo) {
                        fluxz(i,j,k,n) = 0.;
                    }
                });
            }
        }
        if (bc_hi[2] == BCType::foextrap || bc_hi[2] == BCType::ext_dir || bc_hi[2] == SPEC_CONTACT_BC) {
            if (bx_z.bigEnd(2) >= dom.bigEnd(2)+1) {
                int hi = dom.bigEnd(2)+1;
                amrex::ParallelFor(bx_z, nspecies, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (k == hi) {
                        fluxz(i,j,k,n) = 0.;
                    }
                });
            }
        }
#endif
    }
}
