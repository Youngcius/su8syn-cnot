// Exact lower bounds on the real Jacobian rank. C++17, no third-party libraries.
// Standard input: one chronological word per line (x=ab, y=bc, z=ac).
// Each row is a tangent generator 2i (dU) U^dagger in the Pauli basis.
// Local SU(2)^3 at the input, then CZ followed by Ry,Rz on each active wire.
// Replacing CZ by CNOT costs only fixed local gates. All adjoint matrices
// have rational entries. A nonzero minor mod 8191 is nonzero over Q.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>

using Row = std::array<int,64>; // index = a + 4b + 16c, digits 0,1,2,3 = I,X,Y,Z
using Matrix = std::array<Row,65>;
constexpr int p = 8191;
int inv[p];

void cz(Row& r, int a, int b) {
    // a and b are the place values. CZ interchanges XI with XZ,
    // YI with YZ, IX with ZX, IY with ZY, XX with YY, and XY with -YX.
    int c = 21-a-b;
    for (int k=0; k<4; ++k) {
        int t = k*c;
        for (int j : {1,2}) {
            std::swap(r[t+j*a],r[t+j*a+3*b]);
            std::swap(r[t+j*b],r[t+j*b+3*a]);
        }
        std::swap(r[t+a+b],r[t+2*a+2*b]);
        int &u=r[t+a+2*b], &v=r[t+2*a+b];
        std::swap(u,v);
        u=(p-u)%p;
        v=(p-v)%p;
    }
}

void rotate_wire(Matrix& m, int& n, int a, int axis, int t) {
    // tan(theta/2)=t. With (i,j)=(Z,X) for Y or (X,Y) for Z,
    // Ad_R maps i to C*i+S*j and j to -S*i+C*j.
    int den=(1+t*t)%p;
    int C=((1-t*t%p+p)*inv[den])%p, S=2*t*inv[den]%p;
    int i=axis==2 ? 3 : 1, j=axis==2 ? 1 : 2;
    for (int h=0; h<n; ++h) {
        for (int k=0; k<64; k+=4*a) for (int l=0; l<a; ++l) {
            int &u=m[h][k+l+i*a], &v=m[h][k+l+j*a];
            int x=(C*u+(p-S)*v)%p;
            v=(S*u+C*v)%p;
            u=x;
        }
    }
    m[n++][axis*a]=1;
}

int rank_at(const std::string& word, unsigned seed) {
    std::mt19937 rng(seed);
    Matrix m{};
    int n=0;
    for (int a : {1,4,16}) for (int j : {1,2,3}) m[n++][j*a]=1;
    for (char e : word) {
        int a=e=='y' ? 4 : 1, b=e=='x' ? 4 : 16;
        for (int h=0; h<n; ++h) cz(m[h],a,b);
        for (int w : {a,b}) for (int j : {2,3}) rotate_wire(m,n,w,j,1+rng()%(p-1));
    }
    int r=0;
    for (int j=1; j<64; ++j) {
        int h=r;
        while (h<n && !m[h][j]) ++h;
        if (h==n) continue;
        std::swap(m[h],m[r]);
        for (h=r+1; h<n; ++h) if (m[h][j]) {
            int f=p-m[h][j]*inv[m[r][j]]%p;
            for (int k=j; k<64; ++k) m[h][k]=(m[h][k]+f*m[r][k])%p;
        }
        ++r;
    }
    return r;
}

int main() {
    inv[1]=1;
    for (int i=2; i<p; ++i) inv[i]=p-(p/i)*inv[p%i]%p;
    for (int i=1; i<p; ++i)
        if ((i*inv[i])%p!=1 || (1+i*i)%p==0) return 2;
    std::string word;
    while (std::cin >> word) {
        if (word.size()!=14 || word.find_first_not_of("xyz")!=std::string::npos) return 2;
        int best=-1, witness=0;
        for (int s=1; s<=4 && best<63; ++s) {
            int r=rank_at(word,s);
            if (r>best) {best=r; witness=s;}
        }
        std::cout << word << ' ' << best << ' ' << witness << '\n';
    }
    return std::cin.eof() && std::cout ? 0 : 2;
}
