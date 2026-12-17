
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"


# Authentication Headers

def get_auth_headers():

    return {
        "Authorization": (
            f"Bearer {st.session_state.get('access_token', '')}"
        )
    }


# Logout

def logout_user():

    st.session_state.clear()

    st.rerun()


# Validate Session

def validate_session():

    token = st.session_state.get("access_token")

    if not token:
        return False

    try:

        response = requests.get(
            f"{API_URL}/auth/me",
            headers=get_auth_headers(),
            timeout=10
        )

        if response.status_code in (401, 403):

            st.session_state.clear()

            return False

        response.raise_for_status()

        user = response.json()

        st.session_state["user_id"] = user["id"]
        st.session_state["user_name"] = user["full_name"]
        st.session_state["user_email"] = user["email"]

        return True

    except requests.exceptions.RequestException:

        st.error(
            "Unable to verify your session. "
            "Please check the FastAPI backend."
        )

        st.stop()


# Display API Errors

def show_api_error(response):

    try:

        detail = response.json().get(
            "detail",
            "Request failed."
        )

        if isinstance(detail, list):

            for error in detail:
                st.error(error.get("msg", "Invalid input."))

        else:
            st.error(detail)

    except ValueError:

        st.error("Unable to complete request.")


# Login Form

def show_login():

    with st.form("login_form"):

        st.subheader("Welcome Back")

        email = st.text_input(
            "Email Address"
        )

        password = st.text_input(
            "Password",
            type="password"
        )

        submitted = st.form_submit_button(
            "Sign In",
            type="primary",
            use_container_width=True
        )

        if submitted:

            if not email.strip() or not password:

                st.warning(
                    "Enter your email and password."
                )

                return

            try:

                with st.spinner("Signing in..."):

                    response = requests.post(
                        f"{API_URL}/auth/login",
                        json={
                            "email": email.strip(),
                            "password": password
                        },
                        timeout=20
                    )

                if response.status_code == 200:

                    result = response.json()

                    st.session_state.clear()

                    st.session_state["access_token"] = (
                        result["access_token"]
                    )

                    st.session_state["user_id"] = (
                        result["user"]["id"]
                    )

                    st.session_state["user_name"] = (
                        result["user"]["full_name"]
                    )

                    st.session_state["user_email"] = (
                        result["user"]["email"]
                    )

                    st.rerun()

                else:

                    show_api_error(response)

            except requests.exceptions.RequestException:

                st.error(
                    "Backend unavailable. Start FastAPI."
                )


# Registration Form

def show_registration():

    with st.form("registration_form"):

        st.subheader("Create Your Account")

        full_name = st.text_input(
            "Full Name"
        )

        email = st.text_input(
            "Email Address"
        )

        password = st.text_input(
            "Password",
            type="password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password"
        )

        submitted = st.form_submit_button(
            "Create Account",
            type="primary",
            use_container_width=True
        )

        if submitted:

            if not full_name.strip() or not email.strip():

                st.warning("Complete all fields.")

                return

            if len(password) < 8:

                st.warning(
                    "Password must contain at least "
                    "8 characters."
                )

                return

            if password != confirm_password:

                st.error("Passwords do not match.")

                return

            try:

                with st.spinner("Creating account..."):

                    response = requests.post(
                        f"{API_URL}/auth/register",
                        json={
                            "full_name": full_name.strip(),
                            "email": email.strip(),
                            "password": password
                        },
                        timeout=20
                    )

                if response.status_code == 201:

                    st.success(
                        "Registration successful. "
                        "Open the Sign In tab to continue."
                    )

                else:

                    show_api_error(response)

            except requests.exceptions.RequestException:

                st.error("Backend unavailable.")


# Authentication Page

def show_authentication_page():

    left, center, right = st.columns([1, 2, 1])

    with center:

        st.title("📚 Knowledge AI")

        st.caption(
            "AI Document Intelligence & "
            "Enterprise Knowledge Assistant"
        )

        st.divider()

        login_tab, register_tab = st.tabs([
            "Sign In",
            "Create Account"
        ])

        with login_tab:
            show_login()

        with register_tab:
            show_registration()

        st.divider()

        st.caption(
            "Secure document workspace | "
            "JWT Authentication | Argon2"
        )
