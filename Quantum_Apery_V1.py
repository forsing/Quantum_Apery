# Quantum_Apery 



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
==================================================================
Quantum Apery V1
Apery Recurrence
Binomial Quantum States
Coherent Historical Interference
Exact Intersection Normalization
Exact Global MAP
==================================================================

Loto 7/39

Python 3.11.13
Qiskit 1.4.4
Apple Silicon M1
16 GB RAM

Lokalna simulacija kvantnog sistema.

Bez klasicnog ML regresora.
Bez klasifikatora.
Bez matrice tezina W.
Bez projekcije Statevector -> 7 x 39.
Bez slucajnog generisanja kombinacija.
Bez mesanja istorijskih redova.

Matematicka adaptacija Aperyjevih brojeva
i njihove rekurentne strukture.
"""


import random
import math
import itertools

from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from qiskit.circuit.library import UnitaryGate, DiagonalGate


random.seed(39)
np.random.seed(39)


# ================================================================
# CSV FAJLOVI
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# ================================================================
# GLOBALNA PODESAVANJA
# ================================================================

N = 39
K = 7

DIM = K + 1

DATA_QUBITS = 3
TOTAL_QUBITS = 4

TOTAL_COMBINATIONS = math.comb(N, K)

MAX_RUN = 4

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

DETAILS = False
INTERNAL_CHECKS = True

EPS = 1.0e-14
ATOL = 1.0e-9

LEFT_SIZE = 19
RIGHT_SIZE = N - LEFT_SIZE

MAP_BLOCK = 65536
TRAIN_BATCH = 128


# ================================================================
# PARAMETRI ISTORIJSKE MEMORIJE
# ================================================================

@dataclass(frozen=True)
class MemoryParameters:

    depth: int
    decay: float


MEMORY_GRID = (

    MemoryParameters(
        depth=24,
        decay=0.92,
    ),

    MemoryParameters(
        depth=36,
        decay=0.96,
    ),

    MemoryParameters(
        depth=48,
        decay=0.98,
    ),

)


# ================================================================
# PARAMETRI KVANTNE INTERFERENCIJE
# ================================================================

@dataclass(frozen=True)
class QuantumParameters:

    phase: float
    coupling: float


QUANTUM_GRID = tuple(

    QuantumParameters(
        phase=phase,
        coupling=coupling,
    )

    for phase in (
        0.40,
        1.10,
        2.20,
    )

    for coupling in (
        -0.35,
        -0.10,
        0.10,
        0.35,
    )

)


# ================================================================
# STRUKTURE PODATAKA
# ================================================================

@dataclass
class HistoryData:

    draws: np.ndarray
    masks: np.ndarray
    intersections: np.ndarray
    transition_order: np.ndarray


@dataclass
class ContextData:

    indices: np.ndarray
    weights: np.ndarray
    orders: np.ndarray
    observed: np.ndarray


@dataclass
class QuantumDistribution:

    kernel: np.ndarray
    reference_masks: np.ndarray
    reference_orders: np.ndarray
    weights: np.ndarray
    normalizer: float


@dataclass
class Prediction:

    combination: tuple
    probability: float
    amplitude: complex
    checked: int
    enumerated_mass: float


@dataclass
class Result:

    path: Path
    memory: MemoryParameters
    quantum: QuantumParameters
    validation_nll: float
    test_nll: float
    prediction: Prediction
    distribution: QuantumDistribution
    history_size: int


# ================================================================
# POMOCNE FUNKCIJE
# ================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def format_combination(combination):

    return " ".join(
        f"{int(number):02d}"
        for number in combination
    )


def maximum_run(combination):

    values = sorted(
        int(number)
        for number in combination
    )

    if not values:
        return 0

    longest = 1
    current = 1

    for left, right in zip(
        values[:-1],
        values[1:],
    ):

        if right == left + 1:
            current += 1
        else:
            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def verify_combination(
    combination,
    next_constraint=True,
):

    require(
        len(combination) == K,
        "Kombinacija nema sedam brojeva."
    )

    require(
        len(set(combination)) == K,
        "Kombinacija sadrzi duplikate."
    )

    require(
        min(combination) >= 1
        and max(combination) <= N,
        "Kombinacija je van opsega 1-39."
    )

    if next_constraint:

        require(
            maximum_run(combination) <= MAX_RUN,
            "NEXT ima vise od cetiri uzastopna broja."
        )


def safe_comb(n, k):

    if n < 0 or k < 0 or k > n:
        return 0

    return math.comb(
        int(n),
        int(k),
    )


# ================================================================
# UCITAVANJE CSV
# ================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Nedostaje CSV: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = (
                line.replace(",", " ")
                .replace(";", " ")
                .replace("\t", " ")
                .replace('"', "")
            )

            tokens = line.split()

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem {K} brojeva."
                )

            try:

                numbers = tuple(
                    int(token)
                    for token in tokens
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "duplikati."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj van opsega."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= 100,
        "Nedovoljno istorijskih kola."
    )

    return draws


# ================================================================
# BIT MASKE SKUPOVA
# ================================================================

def combination_mask(combination):

    mask = 0

    for number in combination:

        mask |= (
            1 << (int(number) - 1)
        )

    return mask


def decode_mask(mask, size=N):

    mask = int(mask)

    return tuple(

        index + 1

        for index in range(size)

        if mask & (1 << index)

    )


@lru_cache(maxsize=None)
def popcount_table(bits):

    size = 1 << bits

    return np.fromiter(

        (
            int(value).bit_count()
            for value in range(size)
        ),

        dtype=np.uint8,

        count=size,

    )


def vector_popcount(values):

    values = np.asarray(
        values,
        dtype=np.uint64,
    )

    table = popcount_table(
        16
    )

    mask = np.uint64(
        65535
    )

    return (
        table[
            values & mask
        ]
        + table[
            (
                values
                >> np.uint64(16)
            ) & mask
        ]
        + table[
            (
                values
                >> np.uint64(32)
            ) & mask
        ]
        + table[
            (
                values
                >> np.uint64(48)
            ) & mask
        ]
    )


# ================================================================
# APERYJEVI BROJEVI
# ================================================================

"""
A_n =
    sum_{k=0}^n
    C(n,k)^2 C(n+k,k)^2

Pocetne vrednosti:

A_0 = 1
A_1 = 5

Rekurencija:

(n+1)^3 A_(n+1)
    =
    (34n^3 + 51n^2 + 27n + 5) A_n
    - n^3 A_(n-1)

Prvih osam vrednosti:

1
5
73
1445
33001
819005
21460825
584307365

Racunanje koristi egzaktne cele brojeve.
"""


def apery_direct(n):

    return sum(

        math.comb(n, k) ** 2
        * math.comb(n + k, k) ** 2

        for k in range(n + 1)

    )


def apery_recurrence(maximum):

    require(
        maximum >= 0,
        "Neispravan red Aperyjeve rekurencije."
    )

    values = [1]

    if maximum == 0:
        return tuple(values)

    values.append(5)

    for n in range(
        1,
        maximum,
    ):

        multiplier = (
            34 * n ** 3
            + 51 * n ** 2
            + 27 * n
            + 5
        )

        numerator = (
            multiplier * values[n]
            - n ** 3 * values[n - 1]
        )

        denominator = (
            n + 1
        ) ** 3

        require(
            numerator % denominator == 0,
            "Aperyjeva rekurencija nije celobrojna."
        )

        values.append(
            numerator // denominator
        )

    return tuple(values)


APERY_NUMBERS = apery_recurrence(
    K
)


# ================================================================
# KVANTNA APERYJEVA STANJA
# ================================================================

"""
Za svaki red n od 0 do 7:

|A_n> =
    1/sqrt(A_n)
    sum_k C(n,k) C(n+k,k) |k>

Kvadrat amplitude:

P_n(k) =
    C(n,k)^2 C(n+k,k)^2 / A_n

A_n se dobija izvornom rekurencijom.

Osam stanja predstavljaju razlicite
velicine preseka istorijskih sedmorki.
"""


def build_apery_states():

    states = np.zeros(
        (DIM, DIM),
        dtype=np.float64,
    )

    for n in range(DIM):

        normalization = math.sqrt(
            APERY_NUMBERS[n]
        )

        for k in range(n + 1):

            states[n, k] = (
                math.comb(n, k)
                * math.comb(n + k, k)
                / normalization
            )

        norm = float(
            np.dot(
                states[n],
                states[n],
            )
        )

        require(
            abs(norm - 1.0) < ATOL,
            "Aperyjevo stanje nije normalizovano."
        )

    return states


APERY_STATES = build_apery_states()


# ================================================================
# FAZE IZ APERYJEVE REKURENCIJE
# ================================================================

"""
Rekurentni odnosi:

R_n = A_n / A_(n-1)

Logaritamska promena odnosa odredjuje
relativne faze kvantnih modova.

Ovo je nasa konstrukcija kvantnog propagatora.

Aperyjeva originalna rekurencija daje
numericke koeficijente i normalizaciju.
"""


def build_apery_phase_profile():

    ratios = np.ones(
        DIM,
        dtype=np.float64,
    )

    for index in range(
        1,
        DIM,
    ):

        ratios[index] = (
            APERY_NUMBERS[index]
            / APERY_NUMBERS[index - 1]
        )

    profile = np.log(
        ratios
    )

    scale = float(
        np.max(
            np.abs(profile)
        )
    )

    require(
        scale > EPS,
        "Aperyjev fazni profil je degenerisan."
    )

    return profile / scale


APERY_PHASE_PROFILE = (
    build_apery_phase_profile()
)


# ================================================================
# UNITARNA PRIPREMA STANJA
# ================================================================

"""
Householderova transformacija priprema
odgovarajuce Aperyjevo stanje iz |000>.

H = I - 2 |v><v|

v = (e_0 - A_n) / ||e_0 - A_n||

Vazi:

H |000> = |A_n>

H je realan, simetrican i unitaran.
"""


@lru_cache(maxsize=None)
def apery_preparation_matrix(order):

    target = APERY_STATES[
        int(order)
    ]

    origin = np.zeros(
        DIM,
        dtype=np.float64,
    )

    origin[0] = 1.0

    difference = (
        origin - target
    )

    norm = float(
        np.linalg.norm(
            difference
        )
    )

    if norm <= EPS:

        matrix = np.eye(
            DIM,
            dtype=np.float64,
        )

    else:

        vector = (
            difference / norm
        )

        matrix = (
            np.eye(DIM)
            - 2.0
            * np.outer(
                vector,
                vector,
            )
        )

    require(
        np.allclose(
            matrix.T @ matrix,
            np.eye(DIM),
            atol=ATOL,
            rtol=0.0,
        ),
        "Priprema Aperyjevog stanja nije unitarna."
    )

    require(
        np.allclose(
            matrix @ origin,
            target,
            atol=ATOL,
            rtol=0.0,
        ),
        "Neispravna priprema Aperyjevog stanja."
    )

    return matrix


# ================================================================
# QISKIT APERYJEV PROPAGATOR
# ================================================================

"""
Tri podatkovna kubita.

Prva fazna transformacija koristi
odnose Aperyjevih brojeva.

Hadamardova transformacija povezuje
razlicite modove.

Kontrolisane faze omogucavaju
interferenciju izmedju modova.

Druga fazna transformacija vraca
informaciju o rekurentnoj strukturi.
"""


@lru_cache(maxsize=None)
def apery_data_circuit(phase):

    circuit = QuantumCircuit(
        DATA_QUBITS,
        name="AperyEvolution",
    )

    diagonal = np.exp(
        1j
        * float(phase)
        * APERY_PHASE_PROFILE
    )

    circuit.append(
        DiagonalGate(
            diagonal.tolist()
        ),
        range(DATA_QUBITS),
    )

    for qubit in range(
        DATA_QUBITS
    ):

        circuit.h(qubit)

    circuit.cp(
        float(phase) / 2.0,
        0,
        1,
    )

    circuit.cp(
        -float(phase) / 3.0,
        1,
        2,
    )

    circuit.cp(
        float(phase) / 5.0,
        0,
        2,
    )

    second_diagonal = np.exp(
        -0.5j
        * float(phase)
        * APERY_PHASE_PROFILE[::-1]
    )

    circuit.append(
        DiagonalGate(
            second_diagonal.tolist()
        ),
        range(DATA_QUBITS),
    )

    return circuit


@lru_cache(maxsize=None)
def apery_data_operator(phase):

    circuit = apery_data_circuit(
        float(phase)
    )

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    require(
        np.allclose(
            operator.conj().T @ operator,
            np.eye(DIM),
            atol=ATOL,
            rtol=0.0,
        ),
        "Aperyjev propagator nije unitaran."
    )

    return operator


# ================================================================
# QISKIT KONTROLISANA INTERFERENCIJA
# ================================================================

"""
Cetvrti kubit je interferencioni kubit.

Za istorijski red r i kandidatski presek k:

M(r,k) = <A_k|U|A_r>

Kontrolisana grana primenjuje:

V = H_k^dagger U H_r

Pomocni kubit priprema odnos izmedju:

- referentne amplitude
- transformisane Aperyjeve amplitude

Konacna amplituda stanja |0000>:

G(r,k) =
    (1 + beta M(r,k)) / (1 + |beta|)

Predznak beta kontrolise konstruktivnu
ili destruktivnu interferenciju.

Parametri phase i beta uce se iz podataka.
"""


def build_interference_circuit(
    historical_order,
    candidate_overlap,
    parameters,
):

    beta = float(
        parameters.coupling
    )

    magnitude = abs(beta)

    angle = (
        2.0
        * math.atan(
            math.sqrt(magnitude)
        )
    )

    prepare = apery_preparation_matrix(
        int(historical_order)
    )

    unprepare = apery_preparation_matrix(
        int(candidate_overlap)
    ).conj().T

    evolution = apery_data_operator(
        float(parameters.phase)
    )

    transformed = (
        unprepare
        @ evolution
        @ prepare
    )

    controlled = np.eye(
        2 * DIM,
        dtype=np.complex128,
    )

    controlled[
        DIM:,
        DIM:,
    ] = transformed

    circuit = QuantumCircuit(
        TOTAL_QUBITS,
        name="QuantumApery",
    )

    ancilla = 3

    circuit.ry(
        angle,
        ancilla,
    )

    if beta < 0.0:

        circuit.z(
            ancilla
        )

    circuit.append(
        UnitaryGate(
            controlled,
            label="ControlledApery",
        ),
        range(TOTAL_QUBITS),
    )

    circuit.ry(
        -angle,
        ancilla,
    )

    return circuit


def direct_qiskit_amplitude(
    historical_order,
    candidate_overlap,
    parameters,
):

    circuit = build_interference_circuit(
        historical_order,
        candidate_overlap,
        parameters,
    )

    state = Statevector.from_instruction(
        circuit
    )

    norm = float(
        np.sum(
            np.abs(state.data) ** 2
        )
    )

    require(
        abs(norm - 1.0) < ATOL,
        "Qiskit interferencioni registar nije normalizovan."
    )

    return complex(
        state.data[0]
    )


# ================================================================
# KVANTNO JEZGRO PRESEKA
# ================================================================

@lru_cache(maxsize=None)
def quantum_kernel(parameters):

    kernel = np.empty(
        (DIM, DIM),
        dtype=np.complex128,
    )

    for historical_order in range(DIM):

        for candidate_overlap in range(DIM):

            kernel[
                historical_order,
                candidate_overlap,
            ] = direct_qiskit_amplitude(
                historical_order,
                candidate_overlap,
                parameters,
            )

    # Nezavisna analiticka provera konstrukcije.

    operator = apery_data_operator(
        float(parameters.phase)
    )

    overlaps = (
        APERY_STATES
        @ operator
        @ APERY_STATES.T
    ).T

    beta = float(
        parameters.coupling
    )

    expected = (
        1.0
        + beta * overlaps
    ) / (
        1.0 + abs(beta)
    )

    require(
        np.allclose(
            kernel,
            expected,
            atol=1.0e-8,
            rtol=0.0,
        ),
        "Qiskit jezgro i analiticka interferencija nisu saglasni."
    )

    require(
        np.max(
            np.abs(kernel)
        ) <= 1.0 + ATOL,
        "Kvantna amplituda je veca od jedan."
    )

    return kernel


# ================================================================
# ISTORIJSKI PRESECI
# ================================================================

"""
Za istorijsko kolo D_i:

r_i = |D_i presek D_(i-1)|

Za kandidata S:

k_i(S) = |S presek D_i|

Kvantna amplituda istorijske reference:

G(r_i, k_i(S))

Prvo istorijsko kolo nema prethodnika.
Za njega koristimo red nula.

Kontekst svakog prelaza koristi samo
prethodno poznata kola.
"""


def prepare_history(draws):

    masks = np.asarray(
        [
            combination_mask(draw)
            for draw in draws
        ],
        dtype=np.uint64,
    )

    count = len(draws)

    transition_order = np.zeros(
        count,
        dtype=np.uint8,
    )

    transition_order[1:] = (
        vector_popcount(
            masks[1:]
            & masks[:-1]
        )
    )

    maximum_depth = max(
        configuration.depth
        for configuration in MEMORY_GRID
    )

    # Samo istorijski preseci koji mogu biti
    # potrebni u nekom kontekstu.

    intersections = np.zeros(
        (count, maximum_depth + 1),
        dtype=np.uint8,
    )

    intersections[:, 0] = K

    for lag in range(
        1,
        min(
            count,
            maximum_depth + 1,
        ),
    ):

        intersections[
            lag:,
            lag,
        ] = vector_popcount(
            masks[lag:]
            & masks[:-lag]
        )

    require(
        np.all(
            transition_order <= K
        ),
        "Neispravna velicina istorijskog preseka."
    )

    return HistoryData(
        draws=draws,
        masks=masks,
        intersections=intersections,
        transition_order=transition_order,
    )


# ================================================================
# HRONOLOSKI KONTEKSTI
# ================================================================

def make_context(
    history,
    memory,
    end,
):

    require(
        0 < end < len(history.draws),
        "Neispravan kraj istorijskih prelaza."
    )

    depth = memory.depth

    times = np.arange(
        end,
        dtype=np.int64,
    )[:, None]

    lags = np.arange(
        depth,
        dtype=np.int64,
    )[None, :]

    raw_indices = (
        times - lags
    )

    valid = (
        raw_indices >= 0
    )

    indices = np.maximum(
        raw_indices,
        0,
    )

    weights = (
        np.power(
            memory.decay,
            lags,
        )
        * valid
    )

    weights = weights.astype(
        np.float64
    )

    weights /= np.sum(
        weights,
        axis=1,
        keepdims=True,
    )

    orders = (
        history.transition_order[
            indices
        ]
    )

    target_masks = history.masks[
        1:end + 1
    ][:, None]

    reference_masks = (
        history.masks[
            indices
        ]
    )

    observed = vector_popcount(
        target_masks
        & reference_masks
    )

    require(
        np.all(
            indices <= times
        ),
        "Buduci indeks je usao u istorijski kontekst."
    )

    require(
        np.allclose(
            np.sum(
                weights,
                axis=1,
            ),
            1.0,
            atol=ATOL,
            rtol=0.0,
        ),
        "Istorijski doprinosi nisu normalizovani."
    )

    return ContextData(
        indices=indices,
        weights=weights,
        orders=orders,
        observed=observed,
    )


# ================================================================
# KOMBINATORNA NORMALIZACIJA PRESEKA
# ================================================================

"""
Za dve istorijske sedmorke A i B:

h = |A presek B|

Kandidat S ima:

k = |S presek A|
l = |S presek B|

Prostor brojeva delimo u cetiri disjunktne klase:

A presek B           velicine h
A bez B              velicine 7-h
B bez A              velicine 7-h
izvan A i B          velicine N-14+h

Ako kandidat bira j elemenata iz preseka:

C_h(k,l) = sum_j

    C(h,j)
    C(7-h,k-j)
    C(7-h,l-j)
    C(N-14+h,7-k-l+j)

C_h(k,l) daje egzaktan broj sedmorki
sa trazenim presecima.
"""


@lru_cache(maxsize=None)
def intersection_counts(size=N):

    counts = np.zeros(
        (DIM, DIM, DIM),
        dtype=np.float64,
    )

    for h in range(DIM):

        if size - 2 * K + h < 0:
            continue

        for k in range(DIM):

            for ell in range(DIM):

                total = 0

                for j in range(DIM):

                    total += (
                        safe_comb(h, j)
                        * safe_comb(K - h, k - j)
                        * safe_comb(K - h, ell - j)
                        * safe_comb(
                            size - 2 * K + h,
                            K - k - ell + j,
                        )
                    )

                counts[
                    h,
                    k,
                    ell,
                ] = total

        expected = math.comb(
            size,
            K,
        )

        require(
            int(
                np.sum(
                    counts[h]
                )
            ) == expected,
            "Tabela preseka nema ispravan broj kombinacija."
        )

    return counts


# ================================================================
# KVANTNA GRAMOVA NORMALIZACIJA
# ================================================================

"""
Za istorijske reference i i j:

r_i i r_j su redovi Aperyjevih stanja.

h_ij je medjusobni presek referenci.

Definisemo:

B(r_i,r_j,h_ij) =
    sum_{k,l}
    C_h(k,l)
    G(r_i,k)
    conj(G(r_j,l))

Za kandidata S:

A(S) =
    sum_i w_i G(r_i,k_i(S))

Normalizacija:

Z =
    sum_{i,j}
    w_i w_j B(r_i,r_j,h_ij)

Konacna raspodela:

P(S) = |A(S)|^2 / Z

Interferencioni clanovi izmedju istorijskih
referenci ostaju ukljuceni.
"""


@lru_cache(maxsize=None)
def gram_lookup(
    parameters,
    size=N,
):

    kernel = quantum_kernel(
        parameters
    )

    counts = intersection_counts(
        size
    )

    gram = np.einsum(
        "ak,hkl,bl->abh",
        kernel,
        counts,
        kernel.conj(),
        optimize=True,
    )

    require(
        np.allclose(
            gram,
            gram.conj().transpose(
                1,
                0,
                2,
            ),
            atol=1.0e-7,
            rtol=1.0e-10,
        ),
        "Gramova tabela nije hermitska."
    )

    # Doprinosi i,j i j,i su kompleksno konjugovani.
    # U ukupnoj normalizaciji imaginarni delovi se ponistavaju.

    return np.asarray(
        gram.real,
        dtype=np.float64,
    )


def context_normalization(
    history,
    context,
    parameters,
    start,
    stop,
):

    indices = context.indices[
        start:stop
    ]

    orders = context.orders[
        start:stop
    ]

    weights = context.weights[
        start:stop
    ]

    first_indices = indices[
        :,
        :,
        None,
    ]

    second_indices = indices[
        :,
        None,
        :,
    ]

    latest = np.maximum(
        first_indices,
        second_indices,
    )

    lag = np.abs(
        first_indices
        - second_indices
    )

    overlaps = (
        history.intersections[
            latest,
            lag,
        ]
    )

    lookup = gram_lookup(
        parameters
    )

    gram = lookup[
        orders[:, :, None],
        orders[:, None, :],
        overlaps,
    ]

    normalizers = np.einsum(
        "bi,bij,bj->b",
        weights,
        gram,
        weights,
        optimize=True,
    )

    require(
        np.all(
            np.isfinite(normalizers)
        ),
        "Normalizacija sadrzi neispravne vrednosti."
    )

    require(
        np.all(
            normalizers > EPS
        ),
        "Normalizacija kvantne raspodele je nula."
    )

    return normalizers


# ================================================================
# NEGATIVE LOG LIKELIHOOD
# ================================================================

def evaluate_losses(
    history,
    context,
    parameters,
):

    count = len(
        context.indices
    )

    losses = np.empty(
        count,
        dtype=np.float64,
    )

    kernel = quantum_kernel(
        parameters
    )

    for start in range(
        0,
        count,
        TRAIN_BATCH,
    ):

        stop = min(
            start + TRAIN_BATCH,
            count,
        )

        orders = context.orders[
            start:stop
        ]

        observed = context.observed[
            start:stop
        ]

        weights = context.weights[
            start:stop
        ]

        contributions = kernel[
            orders,
            observed,
        ]

        amplitudes = np.sum(
            weights
            * contributions,
            axis=1,
        )

        scores = (
            np.abs(amplitudes) ** 2
        )

        normalizers = context_normalization(
            history,
            context,
            parameters,
            start,
            stop,
        )

        require(
            np.all(
                scores <= normalizers + ATOL
            ),
            "Verovatnoca kombinacije je veca od jedan."
        )

        current = np.full(
            len(scores),
            math.inf,
            dtype=np.float64,
        )

        positive = scores > 0.0

        current[positive] = (
            np.log(
                normalizers[positive]
            )
            - np.log(
                scores[positive]
            )
        )

        losses[
            start:stop
        ] = current

    require(
        not np.any(
            np.isnan(losses)
        ),
        "NLL sadrzi NaN."
    )

    return losses


# ================================================================
# HRONOLOSKA PODELA
# ================================================================

def chronological_split(
    transition_count,
):

    train_end = int(
        transition_count
        * TRAIN_RATIO
    )

    validation_end = int(
        transition_count
        * (
            TRAIN_RATIO
            + VALID_RATIO
        )
    )

    require(
        0 < train_end
        < validation_end
        < transition_count,
        "Neispravna hronoloska podela."
    )

    return (
        train_end,
        validation_end,
    )


# ================================================================
# UCENJE PARAMETARA KVANTNOG KOLA
# ================================================================

def build_loss_table(
    history,
    memory,
    end,
):

    context = make_context(
        history,
        memory,
        end,
    )

    table = {}

    for parameters in QUANTUM_GRID:

        table[parameters] = (
            evaluate_losses(
                history,
                context,
                parameters,
            )
        )

    return table


def choose_quantum_parameters(
    table,
    end,
):

    best_parameters = None
    best_nll = math.inf

    for parameters, losses in table.items():

        require(
            0 < end <= len(losses),
            "Neispravan interval treninga."
        )

        nll = float(
            np.mean(
                losses[:end]
            )
        )

        if nll < best_nll:

            best_nll = nll

            best_parameters = (
                parameters
            )

    require(
        best_parameters is not None,
        "Nisu izabrani kvantni parametri."
    )

    return (
        best_parameters,
        best_nll,
    )


# ================================================================
# IZBOR ISTORIJSKE MEMORIJE
# ================================================================

def select_memory(
    history,
    train_end,
    validation_end,
):

    best_memory = None
    best_validation = math.inf

    for memory in MEMORY_GRID:

        table = build_loss_table(
            history,
            memory,
            validation_end,
        )

        quantum, train_nll = (
            choose_quantum_parameters(
                table,
                train_end,
            )
        )

        validation_nll = float(
            np.mean(
                table[quantum][
                    train_end:validation_end
                ]
            )
        )

        if DETAILS:

            print(
                f"DEPTH {memory.depth} | "
                f"DECAY {memory.decay:.3f} | "
                f"PHASE {quantum.phase:.3f} | "
                f"BETA {quantum.coupling:.3f} | "
                f"TRAIN {train_nll:.8f} | "
                f"VAL {validation_nll:.8f}"
            )

        if validation_nll < best_validation:

            best_validation = (
                validation_nll
            )

            best_memory = memory

        del table

    require(
        best_memory is not None,
        "Nije izabrana istorijska memorija."
    )

    return (
        best_memory,
        best_validation,
    )


# ================================================================
# NEZAVISAN TEST I ZAVRSNO UCENJE
# ================================================================

def evaluate_and_refit(
    history,
    memory,
    validation_end,
):

    transition_count = (
        len(history.draws) - 1
    )

    table = build_loss_table(
        history,
        memory,
        transition_count,
    )

    # Izbor parametara bez test rezultata.

    test_parameters, _ = (
        choose_quantum_parameters(
            table,
            validation_end,
        )
    )

    test_nll = float(
        np.mean(
            table[test_parameters][
                validation_end:
            ]
        )
    )

    # Zavrsni izbor na svim istorijskim prelazima.

    final_parameters, final_nll = (
        choose_quantum_parameters(
            table,
            transition_count,
        )
    )

    return (
        final_parameters,
        test_nll,
        final_nll,
    )


# ================================================================
# NEXT KVANTNA RASPODELA
# ================================================================

def reference_normalizer(
    reference_masks,
    reference_orders,
    weights,
    parameters,
    size=N,
):

    masks = np.asarray(
        reference_masks,
        dtype=np.uint64,
    )

    orders = np.asarray(
        reference_orders,
        dtype=np.int64,
    )

    weights = np.asarray(
        weights,
        dtype=np.float64,
    )

    overlaps = vector_popcount(
        masks[:, None]
        & masks[None, :]
    )

    lookup = gram_lookup(
        parameters,
        size,
    )

    gram = lookup[
        orders[:, None],
        orders[None, :],
        overlaps,
    ]

    normalizer = float(
        weights
        @ gram
        @ weights
    )

    require(
        np.isfinite(normalizer)
        and normalizer > EPS,
        "NEXT normalizacija nije ispravna."
    )

    return normalizer


def build_next_distribution(
    history,
    memory,
    parameters,
):

    count = len(history.draws)

    depth = min(
        memory.depth,
        count,
    )

    indices = np.arange(
        count - 1,
        count - depth - 1,
        -1,
        dtype=np.int64,
    )

    reference_masks = history.masks[
        indices
    ].copy()

    reference_orders = (
        history.transition_order[
            indices
        ].copy()
    )

    weights = np.power(
        memory.decay,
        np.arange(
            depth,
            dtype=np.float64,
        ),
    )

    weights /= np.sum(
        weights
    )

    # Direktna Qiskit rekonstrukcija
    # svih amplituda za NEXT.

    kernel = np.empty(
        (DIM, DIM),
        dtype=np.complex128,
    )

    for historical_order in range(DIM):

        for candidate_overlap in range(DIM):

            kernel[
                historical_order,
                candidate_overlap,
            ] = direct_qiskit_amplitude(
                historical_order,
                candidate_overlap,
                parameters,
            )

    require(
        np.allclose(
            kernel,
            quantum_kernel(parameters),
            atol=ATOL,
            rtol=0.0,
        ),
        "NEXT i trening Qiskit jezgra nisu saglasni."
    )

    normalizer = reference_normalizer(
        reference_masks,
        reference_orders,
        weights,
        parameters,
    )

    return QuantumDistribution(
        kernel=kernel,
        reference_masks=reference_masks,
        reference_orders=reference_orders,
        weights=weights,
        normalizer=normalizer,
    )


def combination_amplitude(
    distribution,
    combination,
):

    mask = np.uint64(
        combination_mask(
            combination
        )
    )

    overlaps = vector_popcount(
        distribution.reference_masks
        & mask
    )

    amplitudes = distribution.kernel[
        distribution.reference_orders,
        overlaps,
    ]

    return complex(
        np.dot(
            distribution.weights,
            amplitudes,
        )
    )


def combination_probability(
    distribution,
    combination,
):

    amplitude = combination_amplitude(
        distribution,
        combination,
    )

    return float(
        abs(amplitude) ** 2
        / distribution.normalizer
    )


# ================================================================
# EGZAKTNI GLOBALNI MAP
# ================================================================

"""
Prostor delimo na dve disjunktne polovine.

Za svaku sedmorku S:

S = L union R

|L| + |R| = 7

Za svaku istorijsku referencu D_i:

|S presek D_i|
    =
    |L presek D_i|
    +
    |R presek D_i|

Time se preseci racunaju odvojeno.

Nije potrebno ponavljati bit operacije
za svih sedam elemenata svake kombinacije.

Pretraga proverava sve kombinacije.

Suma kvadrata amplituda dodatno proverava
nezavisnu kombinatornu normalizaciju.
"""


@lru_cache(maxsize=None)
def subset_masks(
    size,
    count,
):

    if count < 0 or count > size:

        return np.empty(
            0,
            dtype=np.uint64,
        )

    masks = np.fromiter(

        (
            sum(
                1 << position
                for position in subset
            )

            for subset in itertools.combinations(
                range(size),
                count,
            )
        ),

        dtype=np.uint64,

        count=math.comb(
            size,
            count,
        ),

    )

    return masks


def side_intersections(
    masks,
    references,
    bits,
):

    table = popcount_table(
        bits
    )

    output = np.empty(
        (
            len(masks),
            len(references),
        ),
        dtype=np.uint8,
    )

    for index, reference in enumerate(
        references
    ):

        output[:, index] = table[
            masks & reference
        ]

    return output


def valid_masks(
    masks,
    max_run,
):

    overlap = masks.copy()

    for shift in range(
        1,
        max_run + 1,
    ):

        overlap &= (
            masks
            >> np.uint64(shift)
        )

    return overlap == 0


def boundary_runs(
    masks,
    size,
    from_end,
):

    runs = np.zeros(
        len(masks),
        dtype=np.uint8,
    )

    active = np.ones(
        len(masks),
        dtype=np.bool_,
    )

    for offset in range(
        min(K, size)
    ):

        position = (
            size - 1 - offset
            if from_end
            else offset
        )

        selected = (
            (
                masks
                >> np.uint64(position)
            )
            & np.uint64(1)
        ).astype(
            np.bool_
        )

        active &= selected

        runs += active.astype(
            np.uint8
        )

    return runs


def coherent_score_block(
    left_intersections,
    right_intersections,
    weighted_kernel,
):

    rows = len(
        left_intersections
    )

    columns = len(
        right_intersections
    )

    amplitudes = np.zeros(
        (rows, columns),
        dtype=np.complex128,
    )

    for reference in range(
        weighted_kernel.shape[0]
    ):

        overlap = (
            left_intersections[
                :,
                reference,
                None,
            ]
            + right_intersections[
                None,
                :,
                reference,
            ]
        )

        amplitudes += weighted_kernel[
            reference,
            overlap,
        ]

    scores = (
        amplitudes.real ** 2
        + amplitudes.imag ** 2
    )

    return (
        amplitudes,
        scores,
    )


def exact_global_map(
    distribution,
    size=N,
    left_size=LEFT_SIZE,
    max_run=MAX_RUN,
):

    right_size = (
        size - left_size
    )

    require(
        0 < left_size < size,
        "Neispravna podela prostora."
    )

    left_bit_mask = np.uint64(
        (1 << left_size) - 1
    )

    left_references = (
        distribution.reference_masks
        & left_bit_mask
    )

    right_references = (
        distribution.reference_masks
        >> np.uint64(left_size)
    )

    weighted_kernel = (
        distribution.weights[:, None]
        * distribution.kernel[
            distribution.reference_orders
        ]
    )

    best_score = -math.inf
    best_mask = None
    best_amplitude = None

    checked = 0
    total_mass = 0.0

    for left_count in range(
        K + 1
    ):

        right_count = (
            K - left_count
        )

        if left_count > left_size:
            continue

        if right_count > right_size:
            continue

        left_masks = subset_masks(
            left_size,
            left_count,
        )

        right_masks = subset_masks(
            right_size,
            right_count,
        )

        if len(left_masks) == 0:
            continue

        if len(right_masks) == 0:
            continue

        left_intersections = (
            side_intersections(
                left_masks,
                left_references,
                left_size,
            )
        )

        right_intersections = (
            side_intersections(
                right_masks,
                right_references,
                right_size,
            )
        )

        left_valid = valid_masks(
            left_masks,
            max_run,
        )

        right_valid = valid_masks(
            right_masks,
            max_run,
        )

        left_runs = boundary_runs(
            left_masks,
            left_size,
            from_end=True,
        )

        right_runs = boundary_runs(
            right_masks,
            right_size,
            from_end=False,
        )

        checked += (
            len(left_masks)
            * len(right_masks)
        )

        # Obe dimenzije se obradjuju u blokovima.

        right_block = min(
            len(right_masks),
            2048,
        )

        left_block = max(
            1,
            MAP_BLOCK // right_block,
        )

        for left_start in range(
            0,
            len(left_masks),
            left_block,
        ):

            left_stop = min(
                left_start + left_block,
                len(left_masks),
            )

            for right_start in range(
                0,
                len(right_masks),
                right_block,
            ):

                right_stop = min(
                    right_start + right_block,
                    len(right_masks),
                )

                (
                    amplitudes,
                    scores,
                ) = coherent_score_block(
                    left_intersections[
                        left_start:left_stop
                    ],
                    right_intersections[
                        right_start:right_stop
                    ],
                    weighted_kernel,
                )

                # Ukupna masa svih kombinacija.

                total_mass += float(
                    np.sum(
                        scores,
                        dtype=np.float64,
                    )
                )

                # Ogranicenje najvise cetiri
                # uzastopna broja za NEXT.

                invalid = (
                    (
                        ~left_valid[
                            left_start:left_stop,
                            None,
                        ]
                    )
                    | (
                        ~right_valid[
                            None,
                            right_start:right_stop,
                        ]
                    )
                    | (
                        left_runs[
                            left_start:left_stop,
                            None,
                        ]
                        + right_runs[
                            None,
                            right_start:right_stop,
                        ]
                        > max_run
                    )
                )

                scores[invalid] = -np.inf

                flat_index = int(
                    np.argmax(scores)
                )

                row, column = (
                    np.unravel_index(
                        flat_index,
                        scores.shape,
                    )
                )

                score = float(
                    scores[row, column]
                )

                if not np.isfinite(score):
                    continue

                if score <= best_score:
                    continue

                left_mask = int(
                    left_masks[
                        left_start + row
                    ]
                )

                right_mask = int(
                    right_masks[
                        right_start + column
                    ]
                )

                best_mask = (
                    left_mask
                    | (
                        right_mask
                        << left_size
                    )
                )

                best_score = score

                best_amplitude = complex(
                    amplitudes[
                        row,
                        column,
                    ]
                )

    require(
        checked == math.comb(size, K),
        "Nisu pregledane sve kombinacije."
    )

    require(
        best_mask is not None,
        "Globalni MAP nema resenje."
    )

    combination = decode_mask(
        best_mask,
        size,
    )

    require(
        len(combination) == K,
        "MAP nema sedam brojeva."
    )

    require(
        maximum_run(combination)
        <= max_run,
        "MAP ima nedozvoljeni uzastopni niz."
    )

    require(
        math.isclose(
            total_mass,
            distribution.normalizer,
            rel_tol=1.0e-8,
            abs_tol=1.0e-8,
        ),
        "Potpuna enumeracija i Gramova normalizacija nisu saglasne."
    )

    reference_amplitude = (
        combination_amplitude(
            distribution,
            combination,
        )
    )

    require(
        np.isclose(
            reference_amplitude,
            best_amplitude,
            atol=1.0e-10,
            rtol=1.0e-9,
        ),
        "Direktna amplituda i MAP nisu saglasni."
    )

    probability = (
        best_score
        / distribution.normalizer
    )

    require(
        0.0 < probability <= 1.0 + ATOL,
        "Neispravna NEXT verovatnoca."
    )

    if size == N:

        verify_combination(
            combination
        )

    return Prediction(
        combination=combination,
        probability=probability,
        amplitude=best_amplitude,
        checked=checked,
        enumerated_mass=total_mass,
    )


# ================================================================
# INTERNA PROVERA APERYJEVE REKURENCIJE
# ================================================================

def check_apery_recurrence():

    expected = (
        1,
        5,
        73,
        1445,
        33001,
        819005,
        21460825,
        584307365,
    )

    require(
        APERY_NUMBERS == expected,
        "Neispravni Aperyjevi brojevi."
    )

    for n in range(DIM):

        require(
            apery_direct(n)
            == APERY_NUMBERS[n],
            "Direktna suma i Aperyjeva rekurencija se razlikuju."
        )

        state = APERY_STATES[n]

        require(
            abs(
                np.sum(state ** 2)
                - 1.0
            ) < ATOL,
            "Aperyjevo stanje nije normalizovano."
        )


# ================================================================
# INTERNA PROVERA PRIPREME KVANTNIH STANJA
# ================================================================

def check_quantum_preparation():

    for order in range(DIM):

        matrix = (
            apery_preparation_matrix(
                order
            )
        )

        circuit = QuantumCircuit(
            DATA_QUBITS
        )

        circuit.append(
            UnitaryGate(matrix),
            range(DATA_QUBITS),
        )

        state = (
            Statevector.from_instruction(
                circuit
            )
        )

        require(
            np.allclose(
                state.data,
                APERY_STATES[order],
                atol=ATOL,
                rtol=0.0,
            ),
            "Qiskit nije pripremio Aperyjevo stanje."
        )


# ================================================================
# INTERNA PROVERA KVANTNE INTERFERENCIJE
# ================================================================

def check_quantum_interference():

    for parameters in QUANTUM_GRID:

        kernel = quantum_kernel(
            parameters
        )

        require(
            kernel.shape == (DIM, DIM),
            "Neispravna dimenzija kvantnog jezgra."
        )

        require(
            np.all(
                np.isfinite(kernel)
            ),
            "Qiskit jezgro sadrzi neispravne amplitude."
        )

        require(
            np.max(
                np.abs(kernel)
            ) <= 1.0 + ATOL,
            "Neispravna amplituda interferencije."
        )

    zero_parameters = QuantumParameters(
        phase=1.1,
        coupling=0.0,
    )

    zero_kernel = quantum_kernel(
        zero_parameters
    )

    require(
        np.allclose(
            zero_kernel,
            np.ones(
                (DIM, DIM)
            ),
            atol=ATOL,
            rtol=0.0,
        ),
        "Nulta interferencija nije vratila referentnu amplitudu."
    )


# ================================================================
# INTERNA PROVERA PRESEKA
# ================================================================

def check_intersection_counts():

    counts = intersection_counts(
        N
    )

    for h in range(DIM):

        require(
            int(
                np.sum(counts[h])
            ) == TOTAL_COMBINATIONS,
            "Neispravan zbir kombinatornih preseka."
        )

        require(
            np.array_equal(
                counts[h],
                counts[h].T,
            ),
            "Tabela preseka nije simetricna."
        )

    # Kada su istorijske reference jednake,
    # oba preseka moraju imati istu velicinu.

    equal = counts[K]

    diagonal = np.diag(
        np.diag(equal)
    )

    require(
        np.array_equal(
            equal,
            diagonal,
        ),
        "Jednake reference imaju nesaglasne preseke."
    )

    for overlap in range(DIM):

        expected = (
            math.comb(K, overlap)
            * math.comb(
                N - K,
                K - overlap,
            )
        )

        require(
            int(
                equal[
                    overlap,
                    overlap,
                ]
            ) == expected,
            "Neispravan broj jednakih preseka."
        )


# ================================================================
# INTERNA PROVERA NORMALIZACIJE I GLOBALNOG MAP
# ================================================================

def check_exact_distribution():

    size = 15
    left_size = 7

    references = (

        (1, 2, 4, 6, 8, 11, 14),

        (2, 3, 5, 7, 9, 12, 15),

        (1, 4, 5, 8, 10, 13, 15),

        (2, 6, 7, 9, 11, 12, 14),

    )

    masks = np.asarray(
        [
            combination_mask(reference)
            for reference in references
        ],
        dtype=np.uint64,
    )

    orders = np.asarray(
        [
            0,
            1,
            2,
            3,
        ],
        dtype=np.uint8,
    )

    weights = np.asarray(
        [
            0.40,
            0.30,
            0.20,
            0.10,
        ],
        dtype=np.float64,
    )

    parameters = QuantumParameters(
        phase=1.1,
        coupling=-0.35,
    )

    kernel = quantum_kernel(
        parameters
    )

    normalizer = reference_normalizer(
        masks,
        orders,
        weights,
        parameters,
        size,
    )

    distribution = QuantumDistribution(
        kernel=kernel,
        reference_masks=masks,
        reference_orders=orders,
        weights=weights,
        normalizer=normalizer,
    )

    brute_mass = 0.0
    brute_maximum = -math.inf

    for combination in itertools.combinations(
        range(1, size + 1),
        K,
    ):

        candidate = set(
            combination
        )

        amplitude = complex(
            0.0,
            0.0,
        )

        for index, reference in enumerate(
            references
        ):

            overlap = len(
                candidate.intersection(
                    reference
                )
            )

            amplitude += (
                weights[index]
                * kernel[
                    orders[index],
                    overlap,
                ]
            )

        score = abs(
            amplitude
        ) ** 2

        brute_mass += score

        if (
            maximum_run(combination)
            <= MAX_RUN
        ):

            brute_maximum = max(
                brute_maximum,
                score,
            )

    require(
        math.isclose(
            brute_mass,
            normalizer,
            rel_tol=1.0e-9,
            abs_tol=1.0e-8,
        ),
        "Gramova normalizacija nije jednaka potpunoj pretrazi."
    )

    prediction = exact_global_map(
        distribution,
        size=size,
        left_size=left_size,
        max_run=MAX_RUN,
    )

    require(
        math.isclose(
            prediction.probability,
            brute_maximum / brute_mass,
            rel_tol=1.0e-9,
            abs_tol=1.0e-14,
        ),
        "Globalni MAP nije jednak potpunoj pretrazi."
    )


# ================================================================
# INTERNA PROVERA HRONOLOGIJE
# ================================================================

def check_chronology():

    draws = np.asarray(
        [
            [1, 5, 9, 14, 21, 26, 39],
            [2, 6, 10, 15, 22, 27, 38],
            [3, 7, 11, 16, 23, 28, 37],
            [4, 8, 12, 17, 24, 29, 36],
            [5, 9, 13, 18, 25, 30, 35],
            [6, 10, 14, 19, 26, 31, 34],
        ],
        dtype=np.int64,
    )

    complete_history = prepare_history(
        draws
    )

    memory = MEMORY_GRID[0]
    parameters = QUANTUM_GRID[0]

    complete_context = make_context(
        complete_history,
        memory,
        len(draws) - 1,
    )

    complete_losses = evaluate_losses(
        complete_history,
        complete_context,
        parameters,
    )

    for end in range(
        2,
        len(draws) + 1,
    ):

        prefix_history = (
            prepare_history(
                draws[:end]
            )
        )

        prefix_context = make_context(
            prefix_history,
            memory,
            end - 1,
        )

        prefix_losses = evaluate_losses(
            prefix_history,
            prefix_context,
            parameters,
        )

        require(
            np.allclose(
                prefix_losses,
                complete_losses[:end - 1],
                atol=ATOL,
                rtol=0.0,
            ),
            "Buduca kola menjaju ranije predikcije."
        )


# ================================================================
# INTERNE PROVERE
# ================================================================

def run_internal_checks():

    check_apery_recurrence()

    check_quantum_preparation()

    check_quantum_interference()

    check_intersection_counts()

    check_exact_distribution()

    check_chronology()

    if DETAILS:

        print(
            "INTERNE PROVERE | OK"
        )


# ================================================================
# OBRADA JEDNOG CSV FAJLA
# ================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    history = prepare_history(
        draws
    )

    transition_count = (
        len(draws) - 1
    )

    train_end, validation_end = (
        chronological_split(
            transition_count
        )
    )

    # ------------------------------------------------------------
    # 1. Hronoloska validacija istorijske memorije.
    # ------------------------------------------------------------

    memory, validation_nll = (
        select_memory(
            history,
            train_end,
            validation_end,
        )
    )

    # ------------------------------------------------------------
    # 2. Nezavisan test.
    # 3. Zavrsno ucenje na svim istorijskim prelazima.
    # ------------------------------------------------------------

    (
        final_quantum,
        test_nll,
        final_nll,
    ) = evaluate_and_refit(
        history,
        memory,
        validation_end,
    )

    # ------------------------------------------------------------
    # 4. Direktna Qiskit NEXT predikcija.
    # ------------------------------------------------------------

    distribution = build_next_distribution(
        history,
        memory,
        final_quantum,
    )

    # ------------------------------------------------------------
    # 5. Egzaktni globalni MAP.
    # ------------------------------------------------------------

    prediction = exact_global_map(
        distribution
    )

    require(
        prediction.checked
        == TOTAL_COMBINATIONS,
        "Nepotpuna pretraga kombinacija."
    )

    if DETAILS:

        print(
            f"ISTORIJA    | {len(draws)}"
        )

        print(
            f"PRELAZI     | {transition_count}"
        )

        print(
            f"DEPTH       | {memory.depth}"
        )

        print(
            f"DECAY       | {memory.decay:.6f}"
        )

        print(
            f"PHASE       | {final_quantum.phase:.6f}"
        )

        print(
            f"COUPLING    | {final_quantum.coupling:.6f}"
        )

        print(
            f"FINAL NLL   | {final_nll:.8f}"
        )

        print(
            f"GRAM MASS   | {distribution.normalizer:.12e}"
        )

        print(
            f"ENUM MASS   | {prediction.enumerated_mass:.12e}"
        )

        print(
            f"CHECKED     | {prediction.checked}"
        )

        print(
            f"AMPLITUDE   | {prediction.amplitude}"
        )

        print(
            f"P(NEXT)     | {prediction.probability:.12e}"
        )

    return Result(
        path=path,
        memory=memory,
        quantum=final_quantum,
        validation_nll=validation_nll,
        test_nll=test_nll,
        prediction=prediction,
        distribution=distribution,
        history_size=len(draws),
    )


# ================================================================
# PROVERA IDENTICNIH NEXT REZULTATA
# ================================================================

def check_identical_predictions(results):

    for first, second in itertools.combinations(
        results,
        2,
    ):

        if (
            first.prediction.combination
            != second.prediction.combination
        ):

            continue

        distribution_a = (
            first.distribution
        )

        distribution_b = (
            second.distribution
        )

        same_kernel = np.allclose(
            distribution_a.kernel,
            distribution_b.kernel,
            atol=1.0e-12,
            rtol=1.0e-10,
        )

        same_references = np.array_equal(
            distribution_a.reference_masks,
            distribution_b.reference_masks,
        )

        same_orders = np.array_equal(
            distribution_a.reference_orders,
            distribution_b.reference_orders,
        )

        same_weights = (
            distribution_a.weights.shape
            == distribution_b.weights.shape
            and np.allclose(
                distribution_a.weights,
                distribution_b.weights,
                atol=1.0e-12,
                rtol=1.0e-10,
            )
        )

        print()

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(
            first.path.name
        )

        print(
            second.path.name
        )

        if (
            same_kernel
            and same_references
            and same_orders
            and same_weights
        ):

            print(
                "UPOZORENJE | Jednake prediktivne reprezentacije."
            )

            print(
                "Proveriti ulaze i mogucu degeneraciju."
            )

        else:

            print(
                "Razlicite istorijske reprezentacije daju isti MAP."
            )

        if DETAILS:

            print(
                f"ISTORIJA A | {first.history_size}"
            )

            print(
                f"ISTORIJA B | {second.history_size}"
            )

            print(
                f"P NEXT A   | {first.prediction.probability:.12e}"
            )

            print(
                f"P NEXT B   | {second.prediction.probability:.12e}"
            )


# ================================================================
# ISPIS
# ================================================================

def print_header():

    print("=" * 66)

    print(
        "Quantum Apery V1"
    )

    print(
        "Apery Recurrence | Binomial Quantum States"
    )

    print(
        "Qiskit 4 Qubits | Coherent Historical Interference"
    )

    print(
        "Exact Intersection Normalization | Exact Global MAP"
    )

    print("=" * 66)


def print_result(result):

    print()

    print(
        result.path.name
    )

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"NEXT       | "
        f"{format_combination(result.prediction.combination)}"
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print_header()

    if INTERNAL_CHECKS:

        run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_identical_predictions(
        results
    )

    print()

    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Apery V1
Apery Recurrence | Binomial Quantum States
Qiskit 4 Qubits | Coherent Historical Interference
Exact Intersection Normalization | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.54861281
TEST       | NLL 16.54845751
NEXT       | 01 03 07 12 21 22 33

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.54869881
TEST       | NLL 16.54856404
NEXT       | 02 08 12 21 24 26 32

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.54846001
TEST       | NLL 16.54855512
NEXT       | 01 05 13 24 30 34 37

==================================================================
"""



"""
Roger Apéry je koristio posebne rekurencije i kombinatorne sume u dokazu iracionalnosti ζ(3). 


- Apéry Numbers — kombinatorne težine različitih nivoa preklapanja skupova.
- Apéry Recurrence — rekurzivna evolucija istorijskih stanja.
- Quantum Superposition — istovremena reprezentacija osam mogućih veličina preseka sedmorki.
- Quantum Interference — povezivanje amplituda različitih istorijskih prelaza.
- NEXT — zajednička raspodela sa egzaktnim globalnim MAP maksimumom.


Apéryjeve kombinatorne težine i rekurenciju, a Qiskit računa amplitude za NEXT.

Apéryjevu rekurenciju za normalizaciju osam kvantnih stanja. 
Za svako ranije kolo model povezuje dva preseka — sa prethodnim kolom i sa kandidatom za NEXT. 
Zbir verovatnoća proverava se i nezavisnom pretragom svih sedmorki.


- Apéryjeva rekurencija i kombinatorni koeficijenti.
- Osam kvantnih stanja za veličine preseka od 0 do 7.
- Qiskit sa 4 kubita i kontrolisanom interferencijom.
- Koherentno povezivanje istorijskih prelaza.
- Egzaktna normalizacija preko preseka sedmorki.
- Globalni MAP svih 15.380.937 kombinacija.

Bez klasičnog ML regresora. 
Parametri kvantne interferencije biraju se hronološkim učenjem. 
Ovo je moja matematička adaptacija Apéryjevih ideja.


Provereno: Apéryjeva rekurencija, normalizacija kvantnih stanja, kontrolisana interferencija, kombinatorna formula preseka i konstrukcija globalnog MAP-a.

Svi istorijski prelazi učestvuju u završnom učenju. 
Dubina neposrednog konteksta bira se između 24, 36 i 48 kola. 
"""
