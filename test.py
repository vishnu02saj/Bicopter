import torch
import matplotlib.pyplot as plt
from aero.read_airfoil import AirfoilData   # your class file


def main():

    # load airfoil
    airfoil = AirfoilData("aero/airfoils/rc4(10)_100k.dat")

    # create angle range
    alpha = torch.linspace(-10, 10, 100)

    # get coefficients
    cl, cd, cm = airfoil.get_coefficients(alpha)

    # convert to numpy for plotting
    alpha = alpha.cpu().numpy()
    cl = cl.cpu().numpy()
    cd = cd.cpu().numpy()
    cm = cm.cpu().numpy()

    # plot
    plt.figure(figsize=(10,6))

    #plt.plot(alpha, cl, label="Cl")
    #plt.plot(alpha, cd, label="Cd")
    plt.plot(alpha, cm, label="Cm")

    plt.xlabel("Angle of Attack (deg)")
    plt.ylabel("Coefficient")
    plt.title("Airfoil Polar (-180° to 180°)")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()