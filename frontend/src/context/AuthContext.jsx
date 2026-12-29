
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
} from 'react'
import api from '../api/client'

const AuthContext = createContext(null)

const TOKEN_KEY = 'documind_access_token'
const USER_KEY = 'documind_user'

export function AuthProvider({ children }) {
  const [user, setUser] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem(USER_KEY))
    } catch {
      return null
    }
  })

  const [loading, setLoading] = useState(true)

  const logout = useCallback(() => {
    localStorage.removeItem(TOKEN_KEY)
    localStorage.removeItem(USER_KEY)
    setUser(null)
  }, [])

  const login = useCallback(async (email, password) => {
    const formData = new URLSearchParams()
    formData.append('username', email)
    formData.append('password', password)

    const loginResponse = await api.post('/auth/login', formData, {
      headers: {
        'Content-Type': 'application/x-www-form-urlencoded',
      },
    })

    const token = loginResponse.data.access_token

    localStorage.setItem(TOKEN_KEY, token)

    try {
      const profileResponse = await api.get('/auth/me')
      const profile = profileResponse.data

      localStorage.setItem(USER_KEY, JSON.stringify(profile))
      setUser(profile)

      return profile
    } catch (error) {
      logout()
      throw error
    }
  }, [logout])

  useEffect(() => {
    let active = true

    async function verifySession() {
      const token = localStorage.getItem(TOKEN_KEY)

      if (!token) {
        if (active) {
          setLoading(false)
        }
        return
      }

      try {
        const response = await api.get('/auth/me')

        if (active) {
          setUser(response.data)
          localStorage.setItem(USER_KEY, JSON.stringify(response.data))
        }
      } catch {
        if (active) {
          logout()
        }
      } finally {
        if (active) {
          setLoading(false)
        }
      }
    }

    verifySession()

    return () => {
      active = false
    }
  }, [logout])

  return (
    <AuthContext.Provider
      value={{
        user,
        loading,
        login,
        logout,
        isAuthenticated: Boolean(user),
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}

// eslint-disable-next-line react-refresh/only-export-components
export function useAuth() {
  const context = useContext(AuthContext)

  if (!context) {
    throw new Error('useAuth must be used inside AuthProvider.')
  }

  return context
}
