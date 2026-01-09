/**
 * PCoA (Principal Coordinates Analysis) Module
 * Classical Multidimensional Scaling implementation for beta diversity analysis
 */

// @ts-ignore
import { EigenvalueDecomposition, Matrix } from 'https://esm.sh/ml-matrix@6.10.4'

export interface PCoAResult {
  coordinates: number[][]
  explainedVariance: number[]
}

/**
 * Performs Principal Coordinates Analysis (PCoA) on a distance matrix
 * Also known as Classical Multidimensional Scaling (MDS)
 *
 * @param distanceMatrix - Square symmetric matrix of pairwise distances
 * @returns Object containing coordinates and explained variance for the first 2 principal axes
 *
 * @example
 * ```ts
 * const distanceMatrix = [
 *   [0, 0.5, 0.8],
 *   [0.5, 0, 0.6],
 *   [0.8, 0.6, 0]
 * ]
 * const result = calculatePCoA(distanceMatrix)
 * console.log(result.coordinates) // [[x1, y1], [x2, y2], [x3, y3]]
 * console.log(result.explainedVariance) // [percentage1, percentage2]
 * ```
 */
export function calculatePCoA(distanceMatrix: number[][]): PCoAResult {
  const n = distanceMatrix.length

  // Step 1: Square the distance matrix
  const D2 = distanceMatrix.map(row => row.map(d => d * d))

  // Step 2: Apply double centering to get B matrix
  // To get matrix B, you take the matrix of squared distances, subtract the row and column averages so everything is centered around zero,
  // and then multiply by −0.5 to convert those centered distances into an inner-product matrix that can be used for PCoA.
  const rowMeans = D2.map(row => row.reduce((a, b) => a + b, 0) / n)
  const total_mean = rowMeans.reduce((a, b) => a + b, 0) / n

  const B: number[][] = []
  for (let i = 0; i < n; i++) {
    B[i] = []
    for (let j = 0; j < n; j++) {
      B[i][j] = -0.5 * (D2[i][j] - rowMeans[i] - rowMeans[j] + total_mean)
    }
  }

  // Step 3: Eigenvalue decomposition using ml-matrix package
  const matrixB = new Matrix(B)
  const evd = new EigenvalueDecomposition(matrixB)

  // Get eigenvalues and eigenvectors
  const allEigenvalues = evd.realEigenvalues
  const eigenvectorMatrix = evd.eigenvectorMatrix

  // Sort eigenvalues and eigenvectors in descending order
  const eigenPairs = allEigenvalues.map((val: number, idx: number) => ({
    value: val,
    vector: eigenvectorMatrix.getColumn(idx)
  })).sort((a: any, b: any) => b.value - a.value)

  // Get top 2 for coordinates
  const eigenvalues = [eigenPairs[0].value, eigenPairs[1].value]
  const eigenvectors = [eigenPairs[0].vector, eigenPairs[1].vector]

  // Step 4: Calculate principal coordinates
  const coordinates: number[][] = []
  for (let i = 0; i < n; i++) {
    coordinates.push([
      eigenvectors[0][i] * Math.sqrt(Math.abs(eigenvalues[0])),
      eigenvectors[1][i] * Math.sqrt(Math.abs(eigenvalues[1]))
    ])
  }

  // Calculate explained variance percentages
  // Total variance = sum of all POSITIVE eigenvalues
  const totalVariance = eigenPairs
    .map((pair: any) => pair.value)
    .filter((val: number) => val > 1e-10)
    .reduce((sum: number, val: number) => sum + val, 0)
  const explainedVariance = eigenvalues.map(val => (val / totalVariance) * 100)

  return { coordinates, explainedVariance }
}
