#from chromatic_fitting import *
from scipy.interpolate import interp2d,interp1d,RegularGridInterpolator
import astropy.units as u
import astropy.constants as c
from scipy.interpolate import interp2d,interp1d,RegularGridInterpolator
import numpy as np
from resampling import *

def B(lamb,T):
	B = (2*c.h*c.c**2/((lamb.to('m'))**5))/(np.exp(c.h*c.c/((lamb.to('m'))*c.k_B*T))-1)
	return (B).to('W/(m2 micron)')

def get_binned_throughput(grid_lamb):
	tp = np.load('MIRI_LRS_throughput.npy')
	throughput_binned = bintogrid(x=tp[0],y=tp[1],newx=remove_unit(grid_lamb))
	return throughput_binned['x']*u.micron,throughput_binned['y']


def get_sphinx_photons(temperature,logg,logZ,CO,useful_warning=True):
	f = 0
	try:
		if logZ >= 0.0:
			z_find = f'+{logZ}'
		else:
			z_find = f'{logZ}'
		sphinx = np.loadtxt(f'/Users/pawa3371/Downloads/SPHINX_MODELS_MLT_1-2/SPECTRA/Teff_{temperature}.0_logg_{logg}_logZ_{z_find}_CtoO_{CO}_spectra.txt')
		sphinx_wave = sphinx[:,0]
		flux_density_sphinx = (sphinx[:,1])
	except OSError:
		if useful_warning:
			print(f"temp: {temperature} or logg: {logg} or logZ: {logZ} not on the pre-calculated grid! Interpolation will kick in here")
		temp_lower = temperature-(temperature%100)
		temp_upper = (temperature-(temperature%100))+100
		logg_lower = logg-(logg%0.25)
		logg_upper = logg-(logg%0.25)+0.25
		logZ_lower = logZ-(logZ%0.25)
		logZ_upper = logZ-(logZ%0.25)+0.25
		
		x = np.array([temp_lower,temp_upper])
		y = np.array([logg_lower,logg_upper])
		z = np.array([logZ_lower,logZ_upper])
		X,Y,Z = np.meshgrid(x,y,z, indexing='ij')
		sphinx_fluxes = []
		
		flux_density_sphinx = []
		sphinx = np.loadtxt(f'/Users/pawa3371/Downloads/SPHINX_MODELS_MLT_1-2/SPECTRA/Teff_3000.0_logg_5.0_logZ_-0.25_CtoO_0.5_spectra.txt')
		sphinx_wave = sphinx[:,0]
		
		sphinx_fluxes = np.zeros((2,2,2,len(sphinx_wave)))
		
		for i in range (0,2,1):
			for j in range (0,2,1):
				for k in range (0,2,1):
					if Z[i,j,k] >= 0.0:
						z_find = f'+{Z[i,j,k]}'
					else:
						z_find = f'{Z[i,j,k]}'
					#print (X[i,j,k],Y[i,j,k],z_find)
					sphinx = np.loadtxt(f'/Users/pawa3371/Downloads/SPHINX_MODELS_MLT_1-2/SPECTRA/Teff_{X[i,j,k]}.0_logg_{Y[i,j,k]}_logZ_{z_find}_CtoO_{CO}_spectra.txt')
					sphinx_flux = sphinx[:,1]
					sphinx_fluxes[i,j,k] = sphinx_flux
		flux_density_sphinx=[]
		
		x = np.log(x)
		for i in range (0,len(sphinx_wave)):
			data = np.log(sphinx_fluxes)
			f = RegularGridInterpolator((x,y,z),data[:,:,:,i])#interp1d(x,data[0,:,0,i])
			flux_density_sphinx.append(np.exp(f((np.log(temperature),logg,logZ))))

	wave_sphinx = sphinx_wave
	flux_sphinx = (np.array(flux_density_sphinx)*u.W/u.m**2/u.m).to('W/(m2 micron)')
	return wave_sphinx,flux_sphinx
def get_binned_sphinx(grid_lamb,Ts,logg=4.982,logZ=-0.34,CO=0.5):
	
	sphinx_wave,sphinx_flux = get_sphinx_photons(temperature=Ts,logg=logg,logZ=logZ,CO=CO,useful_warning=False)

	bin_sphinx = bintogrid(x=remove_unit(sphinx_wave),y=remove_unit(sphinx_flux),newx=remove_unit(grid_lamb))
	bin_sphinx['y'] = bin_sphinx['y']*u.W/(u.m**2*u.micron)
	bin_sphinx['x'] = bin_sphinx['x']*u.micron
	return bin_sphinx['x'],bin_sphinx['y']

def calculate_eclipse_depth(wavelength_edges,RpRs,Ts,aRs,model="Planck",psurf=None,planck_temp=None,f=1/4,albedo=0,model_only=False,plot=False):
	### A function to calcualte eclipse depth for any planet/star system
	### wavelength_edges = wavelength edges (can be array of edges) such that a finer grid (n=100) will be constructed in these edges
	### model can be "Planck" or "Caroline" if "Planck" you need to provide planck_temp, if "Caroline" you need to provide psurf
	### return wavelengths of finer grid and depths at that specific wavelength
	Ts = int(remove_unit(Ts.to('K')))
	depths = []
	grid_lamb_sphinx = np.linspace(wavelength_edges[0],wavelength_edges[-1],1000)
	sphinx_wave,sphinx_flux = get_binned_sphinx(Ts=Ts,grid_lamb=grid_lamb_sphinx)

	if model == "Caroline_old":
		if psurf == 0.01:
			atm_model = np.loadtxt('ltt1445Ab_psurf0.01_alb0.1_co2_f0.662.spec',skiprows=2)
		if psurf == 0.1:
			atm_model = np.loadtxt('ltt1445Ab_psurf0.1_alb0.1_co2_f0.62.spec',skiprows=2)
		if psurf == 1.0:
			atm_model = np.loadtxt('ltt1445Ab_psurf1.0_alb0.1_co2_f0.436.spec',skiprows=2)
		if psurf == 10.0:
			atm_model = np.loadtxt('ltt1445Ab_psurf10.0_alb0.1_co2_f0.273.spec',skiprows=2)
		if psurf == 100.0:
			atm_model = np.loadtxt('ltt1445Ab_psurf100.0_alb0.1_co2_f0.252.spec',skiprows=2)
			
		atm_wave = atm_model[:,0]*u.micron
		atm_flux = atm_model[:,1]*u.W/(u.m**2*u.m)
		atm_flux = atm_flux.to('W/(m2 micron)')

	if model == "Caroline_new":
		if psurf == 0.01:
			atm_model = np.loadtxt('ltt1445Ab_psurf0.01_alb0.1_co2_f0.662_newparams.spec',skiprows=2)
		if psurf == 0.1:
			atm_model = np.loadtxt('ltt1445Ab_psurf0.1_alb0.1_co2_f0.619_newparams.spec',skiprows=2)
		if psurf == 1.0:
			atm_model = np.loadtxt('ltt1445Ab_psurf1.0_alb0.1_co2_f0.434_newparams.spec',skiprows=2)
		if psurf == 10.0:
			atm_model = np.loadtxt('ltt1445Ab_psurf10.0_alb0.1_co2_f0.272_newparams.spec',skiprows=2)
		if psurf == 100.0:
			atm_model = np.loadtxt('ltt1445Ab_psurf100.0_alb0.1_co2_f0.252_newparams.spec',skiprows=2)
	
		atm_wave = atm_model[:,0]*u.micron
		atm_flux = atm_model[:,1]*u.W/(u.m**2*u.m)
		atm_flux = atm_flux.to('W/(m2 micron)')

	for i in range (0,len(wavelength_edges)-1):
		grid_lamb = np.linspace(wavelength_edges[i],wavelength_edges[i+1],50)
		sphinx = bintogrid(x=remove_unit(sphinx_wave),y=remove_unit(sphinx_flux),newx=remove_unit(grid_lamb))
		wave_sphinx = sphinx['x']*u.micron
		flux_sphinx = sphinx['y']*u.W/(u.m**2*u.micron)

		if model == "Planck":
			if planck_temp == None:
				planck_temp = float(Ts)*u.K*(1/(aRs))**(1./2.)*(f)**(1./4.)*(1-albedo)**(1./4.)
				#print (planck_temp)
			Fp = B(grid_lamb,planck_temp)*np.pi

		if model == "Caroline_old":
			atm_binned = bintogrid(x=remove_unit(atm_wave),y=remove_unit(atm_flux),newx=remove_unit(grid_lamb))
			Fp = atm_binned['y']*u.W/(u.m**2*u.micron)
			

		if model == "Caroline_new":
			atm_binned = bintogrid(x=remove_unit(atm_wave),y=remove_unit(atm_flux),newx=remove_unit(grid_lamb))
			Fp = atm_binned['y']*u.W/(u.m**2*u.micron)
		if model_only:
			depth = RpRs**2*Fp/flux_sphinx
			depths.append(depth)
		else:
			wave_tp,throughput = get_binned_throughput(grid_lamb=grid_lamb)
			depth = RpRs**2*np.trapz((Fp/(c.h*c.c/grid_lamb))*throughput,x=grid_lamb)/np.trapz((flux_sphinx/(c.h*c.c/grid_lamb))*throughput,x=grid_lamb)
			depths.append(depth)
	if plot:
		mid_wave = (wavelength_edges[:-1]+np.diff(wavelength_edges)/2)
		if model == "Planck":
			plt.plot(mid_wave,depths,label=f'model:{model}, planck_temp:{planck_temp}')
		if model == "Caroline_new" or model == "Caroline":
			plt.plot(mid_wave,depths,label=f'model:{model}, psurf:{psurf}')
		plt.ylabel('Eclipse depth (ppm)')
		plt.xlabel(f'Wavelength ($\mu$m)')
		plt.legend()
		plt.show()
	return np.array(depths)



def calculate_model_unc_planck(wave_edges,RpRs,sigma_RpRs,Ts,sigma_Ts,aRs,sigma_aRs,f=None,albedo=0.0,planck_temp=None,model_only=False,plot=False):
	if f == None and planck_temp == None:
		print ("You did not provide either f or planck_temp, we could not proceed!")
	model = "Planck"
	RpRs1 = RpRs-sigma_RpRs
	
	Ts1 = Ts-sigma_Ts
	
	aRs1 = aRs-sigma_aRs
	
	
	E2T = calculate_eclipse_depth(wavelength_edges=wave_edges,RpRs=RpRs,Ts=Ts,aRs=aRs,f=f,albedo=albedo,planck_temp=planck_temp,model=model,model_only=model_only)
	E1T = calculate_eclipse_depth(wavelength_edges=wave_edges,RpRs=RpRs,Ts=Ts1,aRs=aRs,f=f,albedo=albedo,planck_temp=planck_temp,model=model,model_only=model_only)
	dEdTs = (E2T-E1T)/(Ts-Ts1)
	Ts_com = dEdTs**2*(sigma_Ts)**2
	
	E2a = calculate_eclipse_depth(wavelength_edges=wave_edges,RpRs=RpRs,Ts=Ts,aRs=aRs,f=f,albedo=albedo,planck_temp=planck_temp,model=model,model_only=model_only)
	E1a = calculate_eclipse_depth(wavelength_edges=wave_edges,RpRs=RpRs,Ts=Ts,aRs=aRs1,f=f,albedo=albedo,planck_temp=planck_temp,model=model,model_only=model_only)
	dEdaRs = (E2a-E1a)/(aRs-aRs1)
	aRs_com = dEdaRs**2*(sigma_aRs)**2
	
	E2R = calculate_eclipse_depth(wavelength_edges=wave_edges,RpRs=RpRs,Ts=Ts,aRs=aRs,f=f,albedo=albedo,planck_temp=planck_temp,model=model,model_only=model_only)
	E1R = calculate_eclipse_depth(wavelength_edges=wave_edges,RpRs=RpRs1,Ts=Ts,aRs=aRs,f=f,albedo=albedo,planck_temp=planck_temp,model=model,model_only=model_only)
	dEdRpRs = (E2R-E1R)/(RpRs-RpRs1)
	RpRs_com = dEdRpRs**2*(sigma_RpRs)**2
	
	mid_wave = (wave_edges[:-1]+np.diff(wave_edges)/2)
	total = np.sqrt(Ts_com+aRs_com+RpRs_com)
	
	if plot:
		plt.plot(mid_wave,np.sqrt(Ts_com),label=f'T$_s$ component')
		plt.plot(mid_wave,np.sqrt(aRs_com),label=f'a/R$_s$ component')
		plt.plot(mid_wave,np.sqrt(RpRs_com),label=f'R$_p$/R$_s$ component')
		plt.plot(mid_wave,total,label=f'Total')
		plt.xlabel(f'wavelength ($\mu$m)')
		plt.ylabel(f"contribution to Planck model's error")
		plt.legend()
		plt.show()
	return total

def calculate_model_unc_Caroline(wave_edges,psurf,RpRs=0.0454,sigma_RpRs = 0.0012,Ts=3340*u.K,aRs=30.2,Teq=431*u.K,sigma_Teq=8*u.K,model_only=False,plot=False):
	model = "Caroline"
	## Contribution from Teq -> Ts
	delta_Teq = sigma_Teq
	delta_Ts = delta_Teq*Ts/Teq
	
	Ts1 = Ts+delta_Ts
	
	E2_Ts_C = calculate_eclipse_depth(wavelength_edges=wave_edges,RpRs=RpRs,Ts=Ts,aRs=aRs,model=model+'_new',psurf=psurf,model_only=model_only)
	E1_Ts_C = calculate_eclipse_depth(wavelength_edges=wave_edges,RpRs=RpRs,Ts=Ts1,aRs=aRs,model=model+'_old',psurf=psurf,model_only=model_only)
	contribution_Caroline_Ts = (((E2_Ts_C - E1_Ts_C)/(Ts-Ts1))**2)*(delta_Ts)**2
	
	## Contribution from Teq -> a/Rs
	delta_aRs = 2*delta_Teq*aRs/Teq
	aRs1 = aRs+delta_aRs
	E2_aRs_C = calculate_eclipse_depth(wavelength_edges=wave_edges,RpRs=RpRs,Ts=Ts,aRs=aRs,model=model+'_new',psurf=psurf,model_only=model_only)
	E1_aRs_C = calculate_eclipse_depth(wavelength_edges=wave_edges,RpRs=RpRs,Ts=Ts,aRs=aRs1,model=model+'_old',psurf=psurf,model_only=model_only)
	
	contribution_Caroline_aRs = (((E2_aRs_C - E1_aRs_C)/(aRs-aRs1))**2)*(delta_aRs)**2

	## Contribution from RpRs	
	RpRs1 = RpRs+sigma_RpRs
	E2R = calculate_eclipse_depth(wavelength_edges=wave_edges,RpRs=RpRs,Ts=Ts,aRs=aRs,model=model+'_new',psurf=psurf,model_only=model_only)
	E1R = calculate_eclipse_depth(wavelength_edges=wave_edges,RpRs=RpRs1,Ts=Ts,aRs=aRs,model=model+'_new',psurf=psurf,model_only=model_only)
	dEdRpRs = (E2R-E1R)/(RpRs-RpRs1)
	contribution_Caroline_RpRs = dEdRpRs**2*(sigma_RpRs)**2
		
	total_Caroline = contribution_Caroline_Ts+contribution_Caroline_aRs+contribution_Caroline_RpRs
	sigma_Caroline = np.sqrt(total_Caroline)
	
	mid_wave = (wave_edges[:-1]+np.diff(wave_edges)/2)
	
	if plot:
		plt.plot(mid_wave,np.sqrt(contribution_Caroline_Ts),label=f'T$_s$ component')
		plt.plot(mid_wave,np.sqrt(contribution_Caroline_aRs),label=f'a/R$_s$ component')
		plt.plot(mid_wave,np.sqrt(contribution_Caroline_RpRs),label=f'R$_p$/R$_s$ component')
		plt.plot(mid_wave,sigma_Caroline,label=f'Total')
		plt.xlabel(f'wavelength ($\mu$m)')
		plt.ylabel(f"contribution to Caroline model's error")
		plt.legend()
		plt.show()
	return sigma_Caroline
   
def calculate_k_in_koll(m_pla,r_pla):
	### This function is used to calculate k as describe in equation (9) of Koll (2022)
	L = r_pla
	g = c.G*m_pla/r_pla**2
	print (g.to('m/s2'))
	xi = 0.2
	nlw = 2
	cp = 1.056 *u.kJ/(u.kg*u.K)
	R = 296.80 *u.J/(u.kg*u.K)
	cd = 1.9*10**(-3)
	sigma = c.sigma_sb
	beta = R/(cp*nlw)
	k = (L*g*(cd*sigma**2/R)**(1/3)*(1*u.bar)**(-2/3)*(600*u.K)**(4/3))/(xi*beta*cp)
	return k.decompose()

def calculate_chi_square(data,model,uncertainty,n_sigma,df=1):
	### This function is used to calculate chi2 from the data and model
	x2 = np.sum((data-model)**2/(n_sigma**2*uncertainty**2))/df
	return x2

def T_day(albedo,f,Teff,aRs):
	### This function is used to calculate dayside temperature
	# albedo: Bond albedo 
	# f: heat redistribution factor f = 1/4 for fully redistributed, 1/2 for hemisphere redistribution, and 2/3 for instant-reradiation
	# Teff: stellar effective temperature
	# aRs: observed a/Rs 
	# return: Dayside brightness temperature in K
	return (Teff*np.sqrt(1/aRs)*(1-albedo)**(1./4.)*(f)**(1./4.)).decompose() 

def remove_unit(x):
	try:
		return x.value
	except AttributeError:
		return x